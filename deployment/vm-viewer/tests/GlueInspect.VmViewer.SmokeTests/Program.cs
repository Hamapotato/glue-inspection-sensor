using System;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using GlueInspect.VmViewer;
using GlueInspect.VmViewer.Controls;
using GlueInspect.VmViewer.Models;
using GlueInspect.VmViewer.Services;
using GlueInspect.VmViewer.ViewModels;

var testRoot = Path.Combine(Path.GetTempPath(), $"GlueVmViewerTests-{Guid.NewGuid():N}");
try
{
    TestViewportSynchronization();
    TestDefectTypePresentation();
    TestInspectionStatistics();
    await TestBackendSettingsAsync(testRoot);
    await TestBackendPresetSwitchesAsync(testRoot);
    await TestPythonBackendSettingsCatalogAsync();
    await TestPythonCameraBackendAsync(testRoot);
    TestDigitalLineMonitorProtocol();
    await TestCameraMemoryFrameProtocolAsync();
    TestCameraBridgeArguments();
    await TestMemoryFrameReceiverAsync();
    await TestMemoryFramePersistenceAsync(testRoot);
    await TestInputControllerAsync(testRoot);
    await TestTcpReceiverAsync();
    await TestTimeMatchingAndHistoryAsync(testRoot);
    await TestClearScopeAsync(testRoot);
    Console.WriteLine("PASS GlueInspect.VmViewer smoke tests");
}
finally
{
    if (Directory.Exists(testRoot))
        Directory.Delete(testRoot, recursive: true);
}

static void TestViewportSynchronization()
{
    var applied = new List<(ImageViewPane Pane, ImageViewport Viewport)>();
    var synchronizer = new ImageViewportSynchronizer(
        isEnabled: true,
        (pane, viewport) => applied.Add((pane, viewport)));
    var originalViewport = new ImageViewport(1.5, 10, 20);
    var caliperViewport = new ImageViewport(2.25, -30, 45);

    synchronizer.Report(ImageViewPane.Original, originalViewport);
    Assert(applied.Count == 1, "同步开启时未更新另一图片窗格");
    Assert(
        applied[0].Pane == ImageViewPane.Caliper
        && applied[0].Viewport == originalViewport,
        "原图视口未同步到卡尺图");

    synchronizer.Report(ImageViewPane.Caliper, caliperViewport);
    Assert(
        applied.Count == 2
        && applied[1].Pane == ImageViewPane.Original
        && applied[1].Viewport == caliperViewport,
        "卡尺图视口未同步到原图");

    synchronizer.SetEnabled(false);
    applied.Clear();
    synchronizer.Report(ImageViewPane.Original, new ImageViewport(3, 1, 2));
    Assert(applied.Count == 0, "同步关闭后仍错误更新另一图片窗格");

    synchronizer.Report(ImageViewPane.Caliper, caliperViewport);
    Assert(applied.Count == 0, "同步关闭后第二次操作仍错误同步");
    Assert(
        synchronizer.MasterPane == ImageViewPane.Caliper,
        "同步关闭时未记录最后操作的图片窗格");

    synchronizer.SetEnabled(true);
    Assert(
        applied.Count == 1
        && applied[0].Pane == ImageViewPane.Original
        && applied[0].Viewport == caliperViewport,
        "重新开启同步时未以最后操作窗格为准");
}

static void TestDefectTypePresentation()
{
    Assert(
        DefectTypeCatalog.Format([1, 2, 3, 4, 5])
        == "边缘对宽度缺陷、边缘对位置偏移、边缘对阶梯缺陷、"
        + "边缘对断裂缺陷、边缘对气泡缺陷",
        "缺陷类型中文映射错误");
    Assert(
        DefectTypeCatalog.Format([4, 4, 5])
        == "边缘对断裂缺陷 ×2、边缘对气泡缺陷",
        "重复缺陷类型计数错误");
    Assert(
        DefectTypeCatalog.Format([99]) == "未知缺陷",
        "未知缺陷中文显示错误");
    Assert(
        DefectTypeCatalog.Format([]) == "无",
        "无缺陷类型显示错误");
}

static void TestDigitalLineMonitorProtocol()
{
    var high = DigitalLineMonitorProtocol.Parse(
        "LINE|1760000000123|1");
    var low = DigitalLineMonitorProtocol.Parse(
        "LINE|1760000000223|0");
    Assert(
        high.TimestampUnixMs == 1760000000123
        && high.IsHigh
        && low.TimestampUnixMs == 1760000000223
        && !low.IsHigh,
        "GPIO 数字状态采样解析错误");
    Assert(
        DigitalLineMonitorProtocol.TryParse(
            "LINE|1760000000323|1",
            out var combinedSample)
        && combinedSample is { IsHigh: true }
        && !DigitalLineMonitorProtocol.TryParse(
            "[mvs] 普通日志",
            out _),
        "组合采集未正确区分线路采样行与普通日志");

    var rejected = false;
    try
    {
        _ = DigitalLineMonitorProtocol.Parse("LINE|bad|1");
    }
    catch (InvalidDataException)
    {
        rejected = true;
    }
    Assert(rejected, "非法 GPIO 数字状态采样未被拒绝");
}

static void TestInspectionStatistics()
{
    var statistics = new InspectionStatistics();
    statistics.Record("OK", [], 0);
    Assert(
        statistics.TotalFrames == 1
        && statistics.OkFrames == 1
        && statistics.SuccessRate == 1
        && statistics.DefectCounts.Count == 0,
        "首个 OK 结果统计错误");

    statistics.Record("NG", [4, 5], 2);
    Assert(
        statistics.TotalFrames == 2
        && statistics.NgFrames == 1
        && statistics.SuccessRate == 0.5
        && statistics.TotalFlaws == 2,
        "OK/NG 或成功率统计错误");
    Assert(
        statistics.DefectCounts.Any(item => item.TypeCode == 4 && item.Count == 1)
        && statistics.DefectCounts.Any(item => item.TypeCode == 5 && item.Count == 1),
        "NG 缺陷类型未计入统计");

    statistics.Record("NG", [4, 4], 3);
    statistics.Record("UNKNOWN", [], 1);
    var defectCounts = statistics.DefectCounts;
    Assert(
        statistics.TotalFrames == 4
        && statistics.UnknownFrames == 1
        && Math.Abs(statistics.SuccessRate - 0.25) < double.Epsilon,
        "UNKNOWN 未计入成功率分母");
    Assert(
        statistics.TotalFlaws == 6
        && defectCounts[0] == new DefectTypeCount(4, 3)
        && defectCounts.Any(item => item.TypeCode == 0 && item.Count == 2)
        && defectCounts.Any(item => item.TypeCode == 5 && item.Count == 1),
        "缺陷类型累计或未提供类型统计错误");
    Assert(
        defectCounts.All(item => item.DisplayName.Length > 0)
        && new ResultMarker("OK").DisplayText == "OK"
        && new ResultMarker("NG").DisplayText == "NG"
        && new ResultMarker("UNKNOWN").DisplayText == "未知",
        "结果墙或缺陷类型显示文字错误");

    statistics.Reset();
    Assert(
        statistics.TotalFrames == 0
        && statistics.TotalFlaws == 0
        && statistics.DefectCounts.Count == 0
        && statistics.SuccessRate == 0,
        "结果矩阵和统计未完全清零");
}

static async Task TestBackendSettingsAsync(string testRoot)
{
    var settingsPath = Path.Combine(
        testRoot,
        "backend-settings",
        "backend-settings.json");
    var store = new BackendSettingsStore(settingsPath);
    var defaultModelPath = Path.Combine(
        testRoot,
        "models",
        "default-glue-segmenter.onnx");
    var selectedModelPath = Path.Combine(
        testRoot,
        "models",
        "selected-glue-segmenter.onnx");
    Directory.CreateDirectory(Path.GetDirectoryName(defaultModelPath)!);
    await File.WriteAllBytesAsync(defaultModelPath, [1, 2, 3, 4]);
    await File.WriteAllBytesAsync(selectedModelPath, [5, 6, 7, 8]);
    var schema = new BackendSettingsSchema(
        1,
        new BackendModelPathDefinition(
            "segmentation.model_path",
            "分割模型文件路径",
            "测试模型路径",
            defaultModelPath),
        new BackendBooleanSettingDefinition(
            "route_inspection.pose.enabled",
            "启用受限刚体位姿修正",
            "测试位姿开关",
            true),
        [
            new BackendParameterGroupDefinition(
                "test",
                "边缘对测试参数",
                "测试后台页",
                [
                    new BackendParameterDefinition(
                        "route_inspection.geometry.step_px",
                        "卡尺布置步距",
                        "px",
                        "测试卡尺步距",
                        12.0,
                        1.0,
                        500.0,
                        1.0,
                        2),
                    new BackendParameterDefinition(
                        "route_inspection.decide.width_low_ratio",
                        "过窄判定下限比",
                        "× 标准胶宽",
                        "测试过窄阈值",
                        0.75,
                        0.01,
                        0.99,
                        0.01,
                        3),
                    new BackendParameterDefinition(
                        "route_inspection.decide.width_high_ratio",
                        "过宽判定上限比",
                        "× 标准胶宽",
                        "测试过宽阈值",
                        1.25,
                        1.01,
                        10.0,
                        0.01,
                        3),
                ]),
        ]);
    var settings = new BackendSettingsViewModel(
        store,
        _ => Task.FromResult(schema));
    await settings.InitializeAsync();
    Assert(
        settings.IsReady
        && settings.Groups.Count == 1
        && settings.Groups[0].Parameters.Count == 3
        && string.Equals(
            settings.ModelPath,
            Path.GetFullPath(defaultModelPath),
            StringComparison.OrdinalIgnoreCase)
        && !settings.IsOpen,
        "后台参数页未从配置基线建立默认模型和初始字段");
    settings.OpenCommand.Execute(null);
    Assert(settings.IsOpen, "后台参数按钮未切换到独立页面状态");
    settings.CloseCommand.Execute(null);
    Assert(!settings.IsOpen, "后台参数页未返回工作台");

    var parameters = settings.Groups
        .SelectMany(group => group.Parameters)
        .ToDictionary(item => item.Definition.Key);
    parameters["route_inspection.geometry.step_px"].EditValue = "10";
    parameters["route_inspection.decide.width_low_ratio"].EditValue = "0.70";
    parameters["route_inspection.decide.width_high_ratio"].EditValue = "1.32";
    settings.ModelPath = selectedModelPath;
    settings.PoseCorrectionEnabled = false;
    settings.SaveCommand.Execute(null);
    await WaitUntilAsync(
        () => !settings.IsBusy && store.HasSavedSettings,
        "后台参数保存超时");

    var saved = await store.LoadAsync();
    var savedJson = await File.ReadAllTextAsync(store.SettingsPath);
    Assert(
        saved is not null
        && string.Equals(
            saved.ModelPath,
            Path.GetFullPath(selectedModelPath),
            StringComparison.OrdinalIgnoreCase)
        && !saved.PoseCorrectionEnabled
        && saved.Values[
            "route_inspection.geometry.step_px"] == 10.0
        && saved.Values[
            "route_inspection.decide.width_low_ratio"] == 0.70
        && saved.Values[
            "route_inspection.decide.width_high_ratio"] == 1.32,
        "后台模型路径或边缘对参数未保存");
    Assert(
        savedJson.Contains("\"schema_version\"", StringComparison.Ordinal)
        && savedJson.Contains(
            "\"pose_correction_enabled\"",
            StringComparison.Ordinal)
        && savedJson.Contains("\"values\"", StringComparison.Ordinal),
        "后台参数 JSON 未使用 Python 后端约定的字段名");

    var restored = new BackendSettingsViewModel(
        store,
        _ => Task.FromResult(schema));
    await restored.InitializeAsync();
    Assert(
        restored.IsReady
        && string.Equals(
            restored.ModelPath,
            Path.GetFullPath(selectedModelPath),
            StringComparison.OrdinalIgnoreCase)
        && !restored.PoseCorrectionEnabled
        && restored.Groups[0].Parameters
            .Single(item => item.Definition.Key
                == "route_inspection.geometry.step_px")
            .EditValue == "10.00",
        "重新启动后未恢复后台参数");

    restored.Groups[0].Parameters
        .Single(item => item.Definition.Key
            == "route_inspection.geometry.step_px")
        .EditValue = "11";
    restored.SaveCommand.Execute(null);
    await WaitUntilAsync(
        () => !restored.IsBusy
            && restored.Status.StartsWith(
                "参数已保存并应用",
                StringComparison.Ordinal),
        "保存其他参数超时");
    var preserved = await store.LoadAsync();
    Assert(
        preserved is not null
        && string.Equals(
            preserved.ModelPath,
            Path.GetFullPath(selectedModelPath),
            StringComparison.OrdinalIgnoreCase),
        "未修改模型路径时保存其他参数覆盖了上次使用的模型");

    restored.ModelPath = Path.Combine(testRoot, "models", "missing.onnx");
    restored.SaveCommand.Execute(null);
    await WaitUntilAsync(
        () => !restored.IsBusy
            && restored.Status.Contains("模型文件不存在", StringComparison.Ordinal),
        "不存在的模型路径未被保存校验拒绝");

    restored.RestoreDefaultsCommand.Execute(null);
    Assert(
        string.Equals(
            restored.ModelPath,
            Path.GetFullPath(defaultModelPath),
            StringComparison.OrdinalIgnoreCase)
        && restored.PoseCorrectionEnabled
        && restored.Groups[0].Parameters
            .Single(item => item.Definition.Key
                == "route_inspection.geometry.step_px")
            .EditValue == "12.00",
        "恢复初始值未回到配置默认值");

    restored.SaveCommand.Execute(null);
    await WaitUntilAsync(
        () => !restored.IsBusy
            && restored.Status.StartsWith(
                "参数已保存并应用",
                StringComparison.Ordinal),
        "保存默认模型路径超时");
    var savedDefaults = await store.LoadAsync();
    Assert(
        savedDefaults is not null
        && string.Equals(
            savedDefaults.ModelPath,
            Path.GetFullPath(defaultModelPath),
            StringComparison.OrdinalIgnoreCase),
        "恢复初始值后未保存默认模型路径");

    await store.SaveAsync(
        new BackendSettingsSnapshot
        {
            SchemaVersion = 1,
            ModelPath = null,
            PoseCorrectionEnabled = true,
            Values = savedDefaults!.Values,
        });
    var legacy = new BackendSettingsViewModel(
        store,
        _ => Task.FromResult(schema));
    await legacy.InitializeAsync();
    Assert(
        string.Equals(
            legacy.ModelPath,
            Path.GetFullPath(defaultModelPath),
            StringComparison.OrdinalIgnoreCase),
        "旧版空模型路径记录未回落到默认模型");

    await store.SaveAsync(
        new BackendSettingsSnapshot
        {
            SchemaVersion = 1,
            ModelPath = @"D:\old\bf2_f491_rpn\onnx\rpn.onnx",
            PoseCorrectionEnabled = true,
            Values = savedDefaults!.Values,
        });
    var migrated = new BackendSettingsViewModel(
        store,
        _ => Task.FromResult(schema));
    await migrated.InitializeAsync();
    Assert(
        string.Equals(
            migrated.ModelPath,
            Path.GetFullPath(defaultModelPath),
            StringComparison.OrdinalIgnoreCase)
        && migrated.Status.Contains(
            "旧 RPN/VM 模型路径已忽略",
            StringComparison.Ordinal),
        "旧版 RPN 路径未迁移到当前 BF2 mask.onnx 默认模型");
}

static async Task TestBackendPresetSwitchesAsync(string testRoot)
{
    var workspace = Path.Combine(testRoot, "preset-workspace");
    var bf2Folder = ViewerInputPresets.ResolveBf2Folder(workspace)
        ?? throw new InvalidOperationException("未解析 BF2 预设目录");
    var syntheticFolder =
        ViewerInputPresets.ResolveSyntheticSamplesFolder(workspace)
        ?? throw new InvalidOperationException("未解析自生成样本预设目录");
    var syntheticModelPath =
        ViewerInputPresets.ResolveSyntheticMaskModel(workspace)
        ?? throw new InvalidOperationException("未解析自生成样本模型路径");
    var generatedFolder =
        ViewerInputPresets.ResolveGeneratedTestSetFolder(workspace)
        ?? throw new InvalidOperationException("未解析生成测试集目录");
    var generatedTemplate =
        ViewerInputPresets.ResolveGeneratedTestSetTemplate(workspace)
        ?? throw new InvalidOperationException("未解析生成测试集模板");
    Directory.CreateDirectory(bf2Folder);
    WriteTestPng(Path.Combine(bf2Folder, "bf2-001.png"), Colors.Gray);
    WriteTestPng(Path.Combine(bf2Folder, "bf2-002.png"), Colors.Silver);

    foreach (var route in new[] { "route-mask-01", "route-mask-02" })
    {
        var frames = Path.Combine(syntheticFolder, route, "frames");
        Directory.CreateDirectory(frames);
        WriteTestPng(
            Path.Combine(frames, $"{route}-normal.png"),
            Colors.SteelBlue);
        WriteTestPng(
            Path.Combine(frames, $"{route}-break.png"),
            Colors.DarkOrange);
    }
    var overlayFolder = Path.Combine(
        syntheticFolder,
        "route-mask-01",
        "overlays");
    Directory.CreateDirectory(overlayFolder);
    WriteTestPng(Path.Combine(overlayFolder, "ignored-overlay.png"), Colors.Red);
    var generatedFrames = Path.Combine(generatedFolder, "frames");
    Directory.CreateDirectory(generatedFrames);
    WriteTestPng(
        Path.Combine(generatedFrames, "occasional-normal.png"),
        Colors.SeaGreen);
    WriteTestPng(
        Path.Combine(generatedFrames, "occasional-break.png"),
        Colors.IndianRed);
    Directory.CreateDirectory(Path.GetDirectoryName(generatedTemplate)!);
    WriteTestPng(generatedTemplate, Colors.Navy);

    var store = new BackendSettingsStore(
        Path.Combine(testRoot, "preset-settings", "backend-settings.json"));
    var defaultModelPath = Path.Combine(
        testRoot,
        "preset-models",
        "bf2-mask.onnx");
    var customModelPath = Path.Combine(
        testRoot,
        "preset-models",
        "custom-mask.onnx");
    Directory.CreateDirectory(Path.GetDirectoryName(defaultModelPath)!);
    await File.WriteAllBytesAsync(defaultModelPath, [1, 2, 3]);
    await File.WriteAllBytesAsync(customModelPath, [4, 5, 6]);
    Directory.CreateDirectory(Path.GetDirectoryName(syntheticModelPath)!);
    await File.WriteAllBytesAsync(syntheticModelPath, [7, 8, 9]);
    var schema = new BackendSettingsSchema(
        1,
        new BackendModelPathDefinition(
            "segmentation.model_path",
            "分割模型文件路径",
            "测试预设模型路径",
            defaultModelPath),
        new BackendBooleanSettingDefinition(
            "route_inspection.pose.enabled",
            "启用受限刚体位姿修正",
            "测试位姿开关",
            true),
        [
            new BackendParameterGroupDefinition(
                "test",
                "预设测试参数",
                "测试后台页",
                [
                    new BackendParameterDefinition(
                        "route_inspection.decide.width_low_ratio",
                        "过窄判定下限比",
                        "× 标准胶宽",
                        "测试过窄阈值",
                        0.75,
                        0.01,
                        0.99,
                        0.01,
                        3),
                    new BackendParameterDefinition(
                        "route_inspection.decide.width_high_ratio",
                        "过宽判定上限比",
                        "× 标准胶宽",
                        "测试过宽阈值",
                        1.25,
                        1.01,
                        10.0,
                        0.01,
                        3),
                ]),
        ]);
    var requestedFolders = new List<string>();
    var requestedTemplates = new List<string?>();
    var settings = new BackendSettingsViewModel(
        store,
        _ => Task.FromResult(schema),
        workspace,
        folder =>
        {
            requestedFolders.Add(folder);
            return Task.CompletedTask;
        },
        template =>
        {
            requestedTemplates.Add(template);
            return Task.CompletedTask;
        });
    await settings.InitializeAsync();
    settings.ModelPath = customModelPath;

    Assert(
        settings.SwitchToBf2Command.CanExecute(null)
        && settings.SwitchToSyntheticSamplesCommand.CanExecute(null)
        && settings.SwitchToGeneratedTestSetCommand.CanExecute(null),
        "后台参数页预设命令在目录有效时未启用");

    settings.SwitchToBf2Command.Execute(null);
    await WaitUntilAsync(
        () => !settings.IsBusy && requestedFolders.Count == 1,
        "一键切换到 BF2 超时");
    var bf2Saved = await store.LoadAsync();
    Assert(
        string.Equals(
            requestedFolders[0],
            bf2Folder,
            StringComparison.OrdinalIgnoreCase)
        && string.Equals(
            settings.ModelPath,
            Path.GetFullPath(defaultModelPath),
            StringComparison.OrdinalIgnoreCase)
        && bf2Saved?.ModelPath == Path.GetFullPath(defaultModelPath)
        && requestedTemplates.Count == 1
        && requestedTemplates[0] is null
        && settings.IsBf2PresetActive
        && !settings.IsSyntheticPresetActive
        && !settings.IsGeneratedTestSetPresetActive
        && settings.ActiveInputPresetText.Contains(
            "BF2-F491 实拍样本",
            StringComparison.Ordinal),
        "BF2 预设未同时切换输入目录并恢复默认掩膜模型");

    settings.ModelPath = customModelPath;
    settings.SwitchToSyntheticSamplesCommand.Execute(null);
    await WaitUntilAsync(
        () => !settings.IsBusy && requestedFolders.Count == 2,
        "一键切换到自生成样本超时");
    var syntheticListing = FolderImageCatalog.Open(syntheticFolder);
    var syntheticSaved = await store.LoadAsync();
    Assert(
        string.Equals(
            requestedFolders[1],
            syntheticFolder,
            StringComparison.OrdinalIgnoreCase)
        && syntheticListing.ImagePaths.Count == 4
        && syntheticListing.ImagePaths.All(
            path => path.Contains(
                $"{Path.DirectorySeparatorChar}frames{Path.DirectorySeparatorChar}",
                StringComparison.OrdinalIgnoreCase))
        && string.Equals(
            syntheticSaved?.ModelPath,
            Path.GetFullPath(syntheticModelPath),
            StringComparison.OrdinalIgnoreCase)
        && string.Equals(
            settings.ModelPath,
            Path.GetFullPath(syntheticModelPath),
            StringComparison.OrdinalIgnoreCase)
        && settings.Status.Contains("4 张", StringComparison.Ordinal)
        && requestedTemplates.Count == 2
        && requestedTemplates[1] is null
        && !settings.IsBf2PresetActive
        && settings.IsSyntheticPresetActive
        && !settings.IsGeneratedTestSetPresetActive
        && settings.ActiveInputPresetText.Contains(
            "自生成胶路样本",
            StringComparison.Ordinal),
        "自生成样本预设未汇总路线 frames、排除 overlays 或未切换到专用掩膜模型");

    settings.ModelPath = customModelPath;
    settings.SwitchToGeneratedTestSetCommand.Execute(null);
    await WaitUntilAsync(
        () => !settings.IsBusy && requestedFolders.Count == 3,
        "一键切换到生成测试集超时");
    var generatedListing = FolderImageCatalog.Open(generatedFolder);
    var generatedSaved = await store.LoadAsync();
    Assert(
        string.Equals(
            requestedFolders[2],
            generatedFolder,
            StringComparison.OrdinalIgnoreCase)
        && generatedListing.ImagePaths.Count == 2
        && generatedListing.ImagePaths.All(
            path => path.Contains(
                $"{Path.DirectorySeparatorChar}frames{Path.DirectorySeparatorChar}",
                StringComparison.OrdinalIgnoreCase))
        && requestedTemplates.Count == 3
        && string.Equals(
            requestedTemplates[2],
            Path.GetFullPath(generatedTemplate),
            StringComparison.OrdinalIgnoreCase)
        && string.Equals(
            generatedSaved?.ModelPath,
            Path.GetFullPath(syntheticModelPath),
            StringComparison.OrdinalIgnoreCase)
        && !settings.IsBf2PresetActive
        && !settings.IsSyntheticPresetActive
        && settings.IsGeneratedTestSetPresetActive
        && settings.Status.Contains(
            "总体胶路检测",
            StringComparison.Ordinal)
        && settings.ActiveInputPresetText.Contains(
            "生成测试集",
            StringComparison.Ordinal),
        "生成测试集预设未加载 occasional、route 模型和 route-set-01 总体模板");

    settings.TrackActiveInputFolder(Path.Combine(workspace, "custom-input"));
    Assert(
        !settings.IsBf2PresetActive
        && !settings.IsSyntheticPresetActive
        && !settings.IsGeneratedTestSetPresetActive
        && settings.ActiveInputPresetText.Contains(
            "自定义样本文件夹",
            StringComparison.Ordinal),
        "自定义样本文件夹错误高亮了内置预设按钮");
}

static async Task TestPythonCameraBackendAsync(string testRoot)
{
    var workspace = Path.Combine(testRoot, "python-camera-backend");
    var scripts = Path.Combine(workspace, "scripts");
    Directory.CreateDirectory(scripts);
    await File.WriteAllTextAsync(
        Path.Combine(scripts, "inspect_bf2_mask_frame.py"),
        """
        import argparse
        import json
        import sys
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", required=True)
        parser.add_argument("--width", required=True, type=int)
        parser.add_argument("--height", required=True, type=int)
        parser.add_argument("--stride", required=True, type=int)
        parser.add_argument("--pixel-format", required=True)
        parser.add_argument("--memory-stdin", action="store_true")
        args, _ = parser.parse_known_args()
        pixels = sys.stdin.buffer.read()
        expected = args.height * args.stride
        if len(pixels) != expected:
            raise SystemExit(f"byte mismatch: {len(pixels)} != {expected}")
        output = Path(args.out)
        output.mkdir(parents=True, exist_ok=True)
        (output / "overlay.png").write_bytes(b"fake-png")
        (output / "mask.png").write_bytes(b"fake-png")
        (output / "result.json").write_text(
            json.dumps(
                {
                    "overlay": "overlay.png",
                    "route_map": None,
                    "auxiliary_image": "mask.png",
                    "verdict": "UNKNOWN",
                    "verdict_code": "MASK_SEGMENTATION_ONLY",
                    "message": "测试 BF2 掩膜",
                    "flaw_count": 0,
                    "defect_types": [],
                    "diagnostics": f"收到相机内存字节 {len(pixels)}",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        """,
        Encoding.UTF8);

    var backend = new PythonRouteInspectionBackend(
        new ViewerOptions
        {
            WorkspaceRoot = workspace,
            PythonExecutable = "py",
            PythonPrefixArguments = ["-3"],
        });
    var result = await backend.InspectAsync(
        new InspectionBackendRequest(
            "camera-test",
            ImagePath: null,
            CameraImage: new MemoryImage(
                2,
                2,
                3,
                1,
                [10, 20, 99, 30, 40, 99])),
        Path.Combine(testRoot, "python-camera-output"));

    Assert(
        result.Verdict == "UNKNOWN"
        && result.VerdictCode == "MASK_SEGMENTATION_ONLY"
        && result.RouteMapPath is null
        && result.AuxiliaryImagePath is not null
        && result.Diagnostics.Contains(
            "收到相机内存字节 6",
            StringComparison.Ordinal),
        "Python 相机内存后端未通过标准输入传递像素或未接收 BF2 掩膜图");

    await File.WriteAllTextAsync(
        Path.Combine(scripts, "inspect_route_frame.py"),
        """
        import argparse
        import json
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--image", required=True)
        parser.add_argument("--out", required=True)
        parser.add_argument("--template", required=True)
        args, _ = parser.parse_known_args()
        output = Path(args.out)
        output.mkdir(parents=True, exist_ok=True)
        (output / "overlay.png").write_bytes(b"fake-png")
        (output / "route_map.png").write_bytes(b"fake-png")
        (output / "result.json").write_text(
            json.dumps(
                {
                    "overlay": "overlay.png",
                    "route_map": "route_map.png",
                    "auxiliary_image": None,
                    "verdict": "OK",
                    "verdict_code": "OK",
                    "message": "测试总体胶路",
                    "flaw_count": 0,
                    "defect_types": [],
                    "diagnostics": f"template={args.template}",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        """,
        Encoding.UTF8);
    var routeImage = Path.Combine(testRoot, "route-input.png");
    var routeTemplate = Path.Combine(testRoot, "route-template.png");
    await File.WriteAllBytesAsync(routeImage, [1, 2, 3]);
    await File.WriteAllBytesAsync(routeTemplate, [4, 5, 6]);
    var routeResult = await backend.InspectAsync(
        new InspectionBackendRequest(
            "route-test",
            routeImage,
            TemplatePath: routeTemplate),
        Path.Combine(testRoot, "python-route-output"));
    Assert(
        routeResult.Verdict == "OK"
        && routeResult.VerdictCode == "OK"
        && routeResult.RouteMapPath is not null
        && routeResult.Diagnostics.Contains(
            $"template={routeTemplate}",
            StringComparison.Ordinal),
        "Python 后端未按模板路径选择总体胶路检测程序或未传递模板");
}

static async Task TestPythonBackendSettingsCatalogAsync()
{
    var workspace = WorkspaceLocator.Find()
        ?? throw new InvalidOperationException("未定位仓库根目录");
    var catalog = new PythonBackendSettingsCatalog(
        new ViewerOptions
        {
            WorkspaceRoot = workspace,
            PythonExecutable = "py",
            PythonPrefixArguments = ["-3"],
        });
    var schema = await catalog.LoadAsync();

    Assert(
        schema.ModelPath.Label == "BF2 胶条像素分割模型（ONNX）文件路径"
        && schema.ModelPath.DefaultValue?.EndsWith(
            @"\onnx\mask.onnx",
            StringComparison.OrdinalIgnoreCase) == true
        && schema.Groups.Any(group => group.Id == "rpn_locator"),
        "Python 后台参数 schema 未正确返回 BF2 掩膜模型路径或 RPN 参数组");
}

static async Task TestCameraMemoryFrameProtocolAsync()
{
    var packet = new byte[20];
    Encoding.ASCII.GetBytes("GLUE").CopyTo(packet, 0);
    BitConverter.GetBytes((uint)2).CopyTo(packet, 4);
    BitConverter.GetBytes((uint)2).CopyTo(packet, 8);
    BitConverter.GetBytes((uint)4).CopyTo(packet, 12);
    packet[16] = 10;
    packet[17] = 20;
    packet[18] = 30;
    packet[19] = 40;

    using var stream = new MemoryStream(packet);
    var image = await CameraMemoryFrameProtocol.ReadAsync(stream);
    Assert(
        image is not null
        && image.Width == 2
        && image.Height == 2
        && image.Stride == 2
        && image.PixelFormatCode == 1
        && image.Pixels.SequenceEqual<byte>([10, 20, 30, 40]),
        "GLUE 相机内存帧未正确解析为 Mono8 MemoryImage");
    Assert(
        await CameraMemoryFrameProtocol.ReadAsync(stream) is null,
        "GLUE 相机帧 EOF 未返回空帧");

    packet[0] = (byte)'X';
    using var invalid = new MemoryStream(packet);
    var rejected = false;
    try
    {
        _ = await CameraMemoryFrameProtocol.ReadAsync(invalid);
    }
    catch (InvalidDataException)
    {
        rejected = true;
    }
    Assert(rejected, "非法 GLUE magic 未被拒绝");

    packet[0] = (byte)'G';
    BitConverter.GetBytes((uint)9).CopyTo(packet, 12);
    using var invalidLength = new MemoryStream(packet);
    rejected = false;
    try
    {
        _ = await CameraMemoryFrameProtocol.ReadAsync(invalidLength);
    }
    catch (InvalidDataException)
    {
        rejected = true;
    }
    Assert(rejected, "非法 GLUE 帧长度未被拒绝");
}

static void TestCameraBridgeArguments()
{
    var workspace = WorkspaceLocator.Find();
    Assert(workspace is not null, "相机桥测试找不到仓库根目录");
    var bridge = new HikrobotCameraBridge(
        new ViewerOptions
        {
            WorkspaceRoot = workspace,
            CameraDevice = 1,
            CameraFramesPerSecond = 12.5,
            CameraLineSampleMilliseconds = 25,
            CameraExposureMicroseconds = 2500,
            CameraGainDb = 1.5,
        });
    var external = bridge.CreateStartInfo(
        CameraCaptureMode.ExternalLine2,
        CameraTriggerActivation.RisingEdge);
    var arguments = external.ArgumentList.ToArray();
    Assert(
        string.Equals(
            external.StandardErrorEncoding?.WebName,
            "utf-8",
            StringComparison.OrdinalIgnoreCase),
        "相机 SDK 日志未固定按 UTF-8 解码");
    Assert(
        arguments.Any(argument =>
            argument.EndsWith(
                "camera_mvs_bridge.py",
                StringComparison.OrdinalIgnoreCase))
        && arguments.Contains("external")
        && arguments.Contains("--activation")
        && arguments.Contains("RisingEdge"),
        "工控机模式未生成 Line2 上升沿触发参数");
    Assert(
        arguments.Contains("12.5")
        && arguments.Contains("2500")
        && arguments.Contains("1.5"),
        "相机帧率、曝光或增益参数未传递");

    var lineMonitor = bridge.CreateStartInfo(
        CameraCaptureMode.LineMonitor,
        CameraTriggerActivation.RisingEdge);
    var lineArguments = lineMonitor.ArgumentList.ToArray();
    Assert(
        lineArguments.Contains("line-monitor")
        && lineArguments.Contains("--sample-ms")
        && lineArguments.Contains("25"),
        "GPIO 数字状态监测未生成采样模式或采样周期参数");

    var combined = bridge.CreateStartInfo(
        CameraCaptureMode.ExternalLine2,
        CameraTriggerActivation.RisingEdge,
        monitorLine: true);
    Assert(
        combined.ArgumentList.Contains("external")
        && combined.ArgumentList.Contains("--monitor-line"),
        "工控机触发与波形监测组合模式未生成线路状态采样参数");

    var single = bridge.CreateStartInfo(
        CameraCaptureMode.SoftwareSingle,
        CameraTriggerActivation.RisingEdge);
    Assert(
        single.ArgumentList.Contains("software-once"),
        "拍一帧未使用 software-once 模式");
}

static async Task TestMemoryFrameReceiverAsync()
{
    var firstPacket = BuildFramePacket(
        frameId: 10,
        timestampMs: 1760000000123,
        verdictCode: 1,
        flawCount: 2,
        defectTypes: [4, 5],
        originalWidth: 2,
        originalHeight: 2,
        originalFormat: 1,
        originalPixels: [0, 64, 128, 255],
        caliperWidth: 2,
        caliperHeight: 1,
        caliperFormat: 2,
        caliperPixels: [255, 0, 0, 0, 255, 0]);
    var secondPacket = BuildFramePacket(
        frameId: 11,
        timestampMs: 1760000000223,
        verdictCode: 0,
        flawCount: 0,
        defectTypes: [],
        originalWidth: 2,
        originalHeight: 2,
        originalFormat: 1,
        originalPixels: [1, 2, 3, 4],
        caliperWidth: 2,
        caliperHeight: 1,
        caliperFormat: 2,
        caliperPixels: [0, 255, 0, 0, 0, 255]);

    var parsed = MemoryFrameProtocol.Parse(firstPacket);
    Assert(parsed.FrameId == 10, "内存帧号解析错误");
    Assert(parsed.Verdict == "NG", "内存帧判定解析错误");
    Assert(parsed.FlawCount == 2, "内存帧缺陷数量解析错误");
    Assert(parsed.DefectTypes.SequenceEqual([4, 5]), "内存帧缺陷类型解析错误");
    Assert(
        parsed.DefectTypeText == "边缘对断裂缺陷、边缘对气泡缺陷",
        "内存帧缺陷类型中文显示错误");
    Assert(parsed.Original.PixelFormatText == "Mono8", "内存帧原图像素格式错误");
    Assert(parsed.Caliper.PixelFormatText == "RGB24", "内存帧卡尺图像素格式错误");
    Assert(parsed.RouteMap is null, "GIFR v1 不应伪造第三张总体胶路图");

    var originalBitmap = MemoryImageConverter.ToBitmapSource(parsed.Original);
    Assert(originalBitmap.Format == PixelFormats.Gray8, "Mono8 未转换为 Gray8");
    var originalPixels = new byte[4];
    originalBitmap.CopyPixels(originalPixels, 2, 0);
    Assert(originalPixels.SequenceEqual(new byte[] { 0, 64, 128, 255 }),
        "Mono8 内存像素转换错误");

    var caliperBitmap = MemoryImageConverter.ToBitmapSource(parsed.Caliper);
    Assert(caliperBitmap.Format == PixelFormats.Rgb24, "RGB24 未转换为 Rgb24");
    var caliperPixels = new byte[6];
    caliperBitmap.CopyPixels(caliperPixels, 6, 0);
    Assert(caliperPixels.SequenceEqual(new byte[] { 255, 0, 0, 0, 255, 0 }),
        "RGB24 内存像素转换错误");

    var probe = new TcpListener(IPAddress.Loopback, 0);
    probe.Start();
    var port = ((IPEndPoint)probe.LocalEndpoint).Port;
    probe.Stop();

    using var receiver = new MemoryFrameReceiver();
    var received = new List<MemoryFrame>();
    var receivedAll = new TaskCompletionSource(
        TaskCreationOptions.RunContinuationsAsynchronously);
    receiver.FrameReceived += frame =>
    {
        lock (received)
        {
            received.Add(frame);
            if (received.Count == 2)
                receivedAll.TrySetResult();
        }
        return Task.CompletedTask;
    };
    await receiver.StartAsync("127.0.0.1", port);

    TcpClient? connectedClient = null;
    for (var attempt = 0; attempt < 30 && connectedClient is null; attempt++)
    {
        var candidate = new TcpClient();
        try
        {
            await candidate.ConnectAsync(IPAddress.Loopback, port);
            connectedClient = candidate;
        }
        catch (SocketException)
        {
            candidate.Dispose();
            await Task.Delay(50);
        }
    }

    using (var client = connectedClient
        ?? throw new InvalidOperationException("内存帧测试客户端无法连接"))
    {
        var stream = client.GetStream();
        await stream.WriteAsync(firstPacket.AsMemory(0, 13));
        await Task.Delay(20);
        var combined = firstPacket.Concat(secondPacket).ToArray();
        await stream.WriteAsync(combined.AsMemory(13));
    }

    await receivedAll.Task.WaitAsync(TimeSpan.FromSeconds(3));
    lock (received)
    {
        Assert(received.Count == 2, "内存帧连续接收数量错误");
        Assert(received[0].FrameId == 10 && received[1].FrameId == 11,
            "内存帧连续接收顺序错误");
        Assert(received[1].Verdict == "OK", "第二帧 OK 判定错误");
    }
}

static async Task TestMemoryFramePersistenceAsync(string testRoot)
{
    var historyFolder = Path.Combine(testRoot, "memory-history");
    var store = new HistoryStore(historyFolder);
    var okFrame = BuildFrame(
        frameId: 20,
        timestampMs: 1760000001000,
        verdictCode: 0,
        flawCount: 0,
        defectTypes: [],
        originalPixels: [1, 2, 3, 4],
        caliperPixels: [255, 0, 0, 0, 255, 0]);
    var ngFrame = BuildFrame(
        frameId: 21,
        timestampMs: 1760000002000,
        verdictCode: 1,
        flawCount: 1,
        defectTypes: [4],
        originalPixels: [5, 6, 7, 8],
        caliperPixels: [0, 0, 255, 255, 255, 0]);

    var okRejected = false;
    try
    {
        await store.SaveNgMemoryFrameAsync(okFrame);
    }
    catch (InvalidOperationException)
    {
        okRejected = true;
    }
    Assert(okRejected, "OK 内存帧被错误写入历史");
    Assert(!Directory.Exists(historyFolder)
        || !Directory.EnumerateFiles(historyFolder, "*", SearchOption.AllDirectories).Any(),
        "OK 内存帧产生了磁盘文件");

    var record = await store.SaveNgMemoryFrameAsync(ngFrame);
    Assert(record.Transport == "memory_frame_v1", "内存帧历史来源标记错误");
    Assert(record.FrameId == 21, "内存帧历史帧号错误");
    Assert(record.FlawCount == 1, "内存帧历史缺陷数量错误");
    Assert(record.DefectTypes.SequenceEqual([4]), "内存帧历史缺陷类型错误");
    Assert(record.DefectTypeText == "边缘对断裂缺陷", "历史缺陷类型中文显示错误");
    Assert(File.Exists(Path.Combine(record.RecordDirectory, "original.png")),
        "NG 原图未保存");
    Assert(File.Exists(Path.Combine(record.RecordDirectory, "caliper.png")),
        "NG 卡尺图未保存");
    Assert(File.Exists(Path.Combine(record.RecordDirectory, "record.json")),
        "NG record.json 未保存");

    var routeMapFrame = ngFrame with
    {
        RouteMap = new MemoryImage(
            Width: 2,
            Height: 1,
            Stride: 6,
            PixelFormatCode: 2,
            Pixels: [255, 0, 0, 0, 255, 0]),
        SourceLabel = "sample.png",
    };
    var routeRecord = await store.SaveNgMemoryFrameAsync(routeMapFrame);
    Assert(routeRecord.Transport == "memory_frame_v1_route_map",
        "带总体胶路图的本地帧来源标记错误");
    Assert(
        File.Exists(Path.Combine(routeRecord.RecordDirectory, "route-map.png")),
        "NG 总体胶路图未保存");
    Assert(routeRecord.RouteMapPath is not null,
        "历史记录未保留总体胶路图路径");
    Assert(store.LoadAll().Count == 2, "历史中出现了非 NG 内存帧");
}

static async Task TestInputControllerAsync(string testRoot)
{
    var inputFolder = Path.Combine(testRoot, "controller-input", "frames");
    var fakeOutput = Path.Combine(testRoot, "controller-fake-output");
    Directory.CreateDirectory(inputFolder);
    Directory.CreateDirectory(fakeOutput);
    var firstPath = Path.Combine(inputFolder, "sample-001.png");
    var secondPath = Path.Combine(inputFolder, "sample-002.png");
    WriteTestPng(firstPath, Colors.Gray);
    WriteTestPng(secondPath, Colors.SlateGray);
    var overlayPath = Path.Combine(fakeOutput, "overlay.png");
    var routeMapPath = Path.Combine(fakeOutput, "route-map.png");
    WriteTestPng(overlayPath, Colors.Orange);
    WriteTestPng(routeMapPath, Colors.SteelBlue);

    var listing = FolderImageCatalog.Open(
        Path.GetDirectoryName(inputFolder)!);
    Assert(
        string.Equals(
            listing.EffectiveFolder,
            inputFolder,
            StringComparison.OrdinalIgnoreCase)
        && listing.ImagePaths.Count == 2,
        "文件夹输入源未自动发现 frames 图像");

    var submitted = new List<MemoryFrame>();
    var fakeBackend = new FakeInspectionBackend(overlayPath, routeMapPath);
    var industrialSignal = new FakeIndustrialPcSignalSender();
    var selectionStore = new InputSelectionStore(
        Path.Combine(testRoot, "viewer-settings", "input-selections.json"));
    var approvedClearCount = 0;
    var options = new ViewerOptions
    {
        WorkspaceRoot = WorkspaceLocator.Find(),
        ControllerOutputFolder = Path.Combine(testRoot, "controller-output"),
        HistoryFolder = Path.Combine(testRoot, "controller-history"),
    };
    using var controller = new InputControllerViewModel(
        options,
        fakeBackend,
        frame =>
        {
            submitted.Add(frame);
            return Task.CompletedTask;
        },
        clearApprovedWorkpiece: () =>
        {
            approvedClearCount++;
            return Task.CompletedTask;
        },
        industrialPcSignal: industrialSignal,
        selectionStore: selectionStore);
    await controller.LoadTemplateAsync(routeMapPath);
    Assert(
        controller.HasTemplate
        && string.Equals(
            controller.TemplatePath,
            Path.GetFullPath(routeMapPath),
            StringComparison.OrdinalIgnoreCase),
        "总体模板选择接口未保存模板图片路径");
    var datasetRoot = Path.GetDirectoryName(inputFolder)!;
    WriteTestPng(
        Path.Combine(datasetRoot, "preview_overview.png"),
        Colors.Aquamarine);
    await controller.LoadFolderAsync(datasetRoot);
    Assert(
        controller.Images.Count == 2
        && controller.Images.All(
            item => string.Equals(
                Path.GetDirectoryName(item.FullPath),
                Path.GetFullPath(inputFolder),
                StringComparison.OrdinalIgnoreCase))
        && string.Equals(
            controller.FolderPath,
            Path.GetFullPath(datasetRoot),
            StringComparison.OrdinalIgnoreCase)
        && controller.FolderSummary.Contains(
            "frames",
            StringComparison.OrdinalIgnoreCase)
        && controller.HasTemplate
        && controller.SelectedResult.Contains(
            "总体胶路检测",
            StringComparison.Ordinal)
        && controller.TemplateName.Contains(
            "route-map.png",
            StringComparison.OrdinalIgnoreCase),
        "控制端未保留样本集根目录、从 frames 读取图像或显示已选总体模板");

    using (var restoredController = new InputControllerViewModel(
               options,
               fakeBackend,
               _ => Task.CompletedTask,
               selectionStore: selectionStore))
    {
        await restoredController.RestoreLastSelectionsAsync();
        Assert(
            restoredController.HasTemplate
            && string.Equals(
                restoredController.TemplatePath,
                Path.GetFullPath(routeMapPath),
                StringComparison.OrdinalIgnoreCase)
            && string.Equals(
                restoredController.FolderPath,
                Path.GetFullPath(datasetRoot),
                StringComparison.OrdinalIgnoreCase)
            && restoredController.Images.Count == 2,
            "应用重启后未恢复上次有效的总体模板和图像文件夹");
    }

    controller.SelectedImage = controller.Images[0];
    await WaitUntilAsync(
        () => !controller.IsBusy && submitted.Count >= 1,
        "单击图片未触发自研后端检测");
    Assert(fakeBackend.CallCount >= 1, "单击图片未调用检测后端");
    Assert(
        string.Equals(
            fakeBackend.LastRequest?.TemplatePath,
            Path.GetFullPath(routeMapPath),
            StringComparison.OrdinalIgnoreCase),
        "检测请求未携带当前已选总体模板路径");
    Assert(
        submitted[0].RouteMap is not null
        && submitted[0].SourceLabel == "sample-001.png",
        "单击检测未提交原图、识别叠加图和胶条掩膜三图帧");
    Assert(
        controller.Images[0].Verdict == "NG"
        && controller.Images[0].ResultText.Contains("BROKEN"),
        "控制端图片列表未更新检测结果");

    controller.SelectedImage = controller.Images[1];
    await WaitUntilAsync(
        () => !controller.IsBusy && fakeBackend.RequestedImagePaths.Count >= 2,
        "单击第二张图片未触发检测");
    fakeBackend.RequestedImagePaths.Clear();
    var previousCount = submitted.Count;
    controller.StartContinuousCommand.Execute(null);
    await WaitUntilAsync(
        () => !controller.IsContinuous
            && controller.IsAwaitingReview
            && submitted.Count >= previousCount + 2,
        "连续执行未遍历全部图片并进入人工确认");
    Assert(
        fakeBackend.CallCount >= 3,
        "连续输入没有逐张调用检测后端");
    Assert(
        fakeBackend.RequestedImagePaths.Count == 2
        && fakeBackend.RequestedImagePaths[0] == "sample-001.png"
        && fakeBackend.RequestedImagePaths[1] == "sample-002.png",
        "连续执行未固定从第一张开始并按顺序执行到最后一张");
    Assert(
        controller.ReviewDecisionText.Contains("等待人工判断"),
        "全部图片执行完成后未进入人工判断状态");

    controller.ApproveReviewCommand.Execute(null);
    await WaitUntilAsync(
        () => !controller.IsReviewBusy && !controller.IsAwaitingReview,
        "人工确认通过未完成");
    Assert(
        approvedClearCount == 1 && industrialSignal.FailCount == 0,
        "人工通过未清除本轮矩阵与历史，或错误发送了不通过信号");

    fakeBackend.RequestedImagePaths.Clear();
    controller.StartContinuousCommand.Execute(null);
    await WaitUntilAsync(
        () => !controller.IsContinuous && controller.IsAwaitingReview,
        "第二次连续执行未进入人工确认");
    controller.RejectReviewCommand.Execute(null);
    await WaitUntilAsync(
        () => !controller.IsReviewBusy && !controller.IsAwaitingReview,
        "人工确认不通过未完成");
    Assert(
        industrialSignal.FailCount == 1
        && industrialSignal.LastContext?.TotalImages == 2
        && approvedClearCount == 1,
        "人工不通过未调用工控机接口，或错误清除了矩阵与历史");

    var camera = new NotConfiguredCameraImageSource();
    Assert(!camera.IsConfigured, "未配置相机被错误标记为可用");
    var cameraRejected = false;
    try
    {
        await camera.CaptureAsync();
    }
    catch (NotSupportedException)
    {
        cameraRejected = true;
    }
    Assert(cameraRejected, "未配置相机未明确拒绝采图");
}

static MemoryFrame BuildFrame(
    ulong frameId,
    long timestampMs,
    byte verdictCode,
    int flawCount,
    int[] defectTypes,
    byte[] originalPixels,
    byte[] caliperPixels) =>
    MemoryFrameProtocol.Parse(BuildFramePacket(
        frameId,
        timestampMs,
        verdictCode,
        flawCount,
        defectTypes,
        originalWidth: 2,
        originalHeight: 2,
        originalFormat: 1,
        originalPixels,
        caliperWidth: 2,
        caliperHeight: 1,
        caliperFormat: 2,
        caliperPixels));

static byte[] BuildFramePacket(
    ulong frameId,
    long timestampMs,
    byte verdictCode,
    int flawCount,
    int[] defectTypes,
    int originalWidth,
    int originalHeight,
    ushort originalFormat,
    byte[] originalPixels,
    int caliperWidth,
    int caliperHeight,
    ushort caliperFormat,
    byte[] caliperPixels)
{
    var originalBytesPerPixel = originalFormat == 1 ? 1 : 3;
    var caliperBytesPerPixel = caliperFormat == 1 ? 1 : 3;
    var originalStride = originalWidth * originalBytesPerPixel;
    var caliperStride = caliperWidth * caliperBytesPerPixel;
    Assert(originalPixels.Length == originalStride * originalHeight,
        "测试原图缓冲长度错误");
    Assert(caliperPixels.Length == caliperStride * caliperHeight,
        "测试卡尺图缓冲长度错误");

    var frameLength = checked(
        MemoryFrameProtocol.HeaderSize
        + defectTypes.Length * sizeof(ushort)
        + originalPixels.Length
        + caliperPixels.Length);
    using var stream = new MemoryStream(frameLength);
    using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
    writer.Write(Encoding.ASCII.GetBytes("GIFR"));
    writer.Write((ushort)1);
    writer.Write((ushort)MemoryFrameProtocol.HeaderSize);
    writer.Write((uint)frameLength);
    writer.Write(frameId);
    writer.Write(timestampMs);
    writer.Write(verdictCode);
    writer.Write((byte)0);
    writer.Write((ushort)flawCount);
    writer.Write((ushort)defectTypes.Length);
    writer.Write(originalFormat);
    writer.Write(caliperFormat);
    writer.Write((uint)originalWidth);
    writer.Write((uint)originalHeight);
    writer.Write((uint)originalStride);
    writer.Write((uint)originalPixels.Length);
    writer.Write((uint)caliperWidth);
    writer.Write((uint)caliperHeight);
    writer.Write((uint)caliperStride);
    writer.Write((uint)caliperPixels.Length);
    writer.Write((ushort)0);
    foreach (var defectType in defectTypes)
        writer.Write((ushort)defectType);
    writer.Write(originalPixels);
    writer.Write(caliperPixels);
    writer.Flush();
    return stream.ToArray();
}

static async Task TestTcpReceiverAsync()
{
    var parsed = TcpResultReceiver.ParseMessage("20261124153000123|NG")
        ?? throw new InvalidOperationException("TCP 时间消息未解析");
    Assert(parsed.Verdict == "NG", "TCP 判定解析错误");
    Assert(parsed.SourceTimestamp == DateTime.Parse("2026-11-24 15:30:00.123"),
        "TCP 时间戳解析错误");

    var probe = new TcpListener(IPAddress.Loopback, 0);
    probe.Start();
    var port = ((IPEndPoint)probe.LocalEndpoint).Port;
    probe.Stop();

    using var receiver = new TcpResultReceiver();
    var received = new TaskCompletionSource<ResultMessage>(
        TaskCreationOptions.RunContinuationsAsynchronously);
    receiver.ResultReceived += message => received.TrySetResult(message);
    await receiver.StartAsync("127.0.0.1", port, preferListen: true);

    TcpClient? connectedClient = null;
    for (var attempt = 0; attempt < 30 && connectedClient is null; attempt++)
    {
        var candidate = new TcpClient();
        try
        {
            await candidate.ConnectAsync(IPAddress.Loopback, port);
            connectedClient = candidate;
        }
        catch (SocketException)
        {
            candidate.Dispose();
            await Task.Delay(50);
        }
    }

    using (var client = connectedClient
        ?? throw new InvalidOperationException("TCP 测试客户端无法连接"))
    {
        var payload = Encoding.UTF8.GetBytes("20261124153000123|OK");
        await client.GetStream().WriteAsync(payload);
    }

    var actual = await received.Task.WaitAsync(TimeSpan.FromSeconds(3));
    Assert(actual.Verdict == "OK", "TCP 接收判定错误");
    Assert(actual.SourceTimestamp == parsed.SourceTimestamp, "TCP 接收时间错误");
}

static async Task TestTimeMatchingAndHistoryAsync(string testRoot)
{
    var imagesFolder = Path.Combine(testRoot, "matching-images");
    var historyFolder = Path.Combine(testRoot, "matching-history");
    Directory.CreateDirectory(imagesFolder);

    var original = Path.Combine(imagesFolder, "original_20261124151438471.bmp");
    var caliper = Path.Combine(imagesFolder, "caliper_20261124151438470.bmp");
    await File.WriteAllBytesAsync(original, new byte[64]);
    await File.WriteAllBytesAsync(caliper, new byte[64]);

    var snapshot = ImagePairService.FindNearest(
        imagesFolder,
        DateTime.Parse("2026-11-24 15:14:38.471"),
        TimeSpan.FromSeconds(2),
        fallbackToLatest: false);
    Assert(snapshot.OriginalPath == original, "最近原图匹配错误");
    Assert(snapshot.CaliperPath == caliper, "最近卡尺图匹配错误");
    Assert(snapshot.OriginalTimestamp == DateTime.Parse("2026-11-24 15:14:38.471"),
        "原图时间错误");
    Assert(snapshot.CaliperTimestamp == DateTime.Parse("2026-11-24 15:14:38.470"),
        "卡尺图时间错误");
    Assert(await ImagePairService.AreFilesStableAsync(snapshot, TimeSpan.FromMilliseconds(80)),
        "已写完图片未通过稳定性检查");

    var store = new HistoryStore(historyFolder);
    var record = await store.SaveAsync(
        new ResultMessage("NG", null, null, null, null, "NG"),
        snapshot);
    Assert(Regex.IsMatch(record.Sequence!, @"^\d{17}$"), "记录号不是 17 位时间格式");
    Assert(record.OriginalTimestamp == snapshot.OriginalTimestamp, "历史原图时间未保存");
    Assert(record.CaliperTimestamp == snapshot.CaliperTimestamp, "历史卡尺图时间未保存");

    var missing = ImagePairService.FindNearest(
        imagesFolder,
        DateTime.Parse("2026-11-24 16:00:00"),
        TimeSpan.FromSeconds(2),
        fallbackToLatest: false);
    Assert(missing.OriginalPath is null && missing.CaliperPath is null,
        "时间窗口外错误回退到旧图");

    var writableOriginal = Path.Combine(imagesFolder, "original_20261124160000000.bmp");
    var writableCaliper = Path.Combine(imagesFolder, "caliper_20261124160000000.bmp");
    await File.WriteAllBytesAsync(writableOriginal, new byte[32]);
    await File.WriteAllBytesAsync(writableCaliper, new byte[32]);
    var writingSnapshot = new ImageSnapshot(
        writableOriginal,
        writableCaliper,
        null,
        null,
        null,
        null,
        DateTime.Now,
        2);

    await using var writer = new FileStream(
        writableOriginal,
        FileMode.Append,
        FileAccess.Write,
        FileShare.ReadWrite);
    var appendTask = AppendAfterDelayAsync(writer);
    var stableWhileWriting = await ImagePairService.AreFilesStableAsync(
        writingSnapshot,
        TimeSpan.FromMilliseconds(150));
    Assert(!stableWhileWriting, "正在写入的图片被错误判定为稳定");
    await appendTask;
}

static async Task TestClearScopeAsync(string testRoot)
{
    var imagesFolder = Path.Combine(testRoot, "clear-images");
    var historyFolder = Path.Combine(testRoot, "clear-history");
    var nestedFolder = Path.Combine(imagesFolder, "nested");
    Directory.CreateDirectory(nestedFolder);

    var original = Path.Combine(imagesFolder, "original_20261124170000000.bmp");
    var caliper = Path.Combine(imagesFolder, "caliper_20261124170000000.bmp");
    var keep = Path.Combine(imagesFolder, "keep.txt");
    var nestedImage = Path.Combine(nestedFolder, "keep.bmp");
    await File.WriteAllBytesAsync(original, [1, 2, 3]);
    await File.WriteAllBytesAsync(caliper, [4, 5, 6]);
    await File.WriteAllTextAsync(keep, "keep");
    await File.WriteAllBytesAsync(nestedImage, [7, 8, 9]);

    var snapshot = new ImageSnapshot(
        original,
        caliper,
        null,
        null,
        DateTime.Parse("2026-11-24 17:00:00"),
        DateTime.Parse("2026-11-24 17:00:00"),
        DateTime.Now,
        2);
    var store = new HistoryStore(historyFolder);
    await store.SaveAsync(
        new ResultMessage("OK", null, null, null, null, "OK"),
        snapshot);

    var historyCleanup = await store.ClearAllAsync();
    var imageCleanup = await ImagePairService.ClearOutputImagesAsync(imagesFolder);
    Assert(historyCleanup.DeletedCount > 0 && !Directory.EnumerateFileSystemEntries(historyFolder).Any(),
        "历史目录未清空");
    Assert(imageCleanup.DeletedCount == 2, "目标目录图片删除数量错误");
    Assert(!File.Exists(original) && !File.Exists(caliper), "目标目录图片未删除");
    Assert(File.Exists(keep), "非图片文件被误删");
    Assert(File.Exists(nestedImage), "子目录图片被越界删除");
}

static async Task AppendAfterDelayAsync(FileStream writer)
{
    await Task.Delay(60);
    await writer.WriteAsync(new byte[64]);
    await writer.FlushAsync();
}

static async Task WaitUntilAsync(Func<bool> condition, string message)
{
    var deadline = DateTime.UtcNow.AddSeconds(5);
    while (!condition())
    {
        if (DateTime.UtcNow >= deadline)
            throw new InvalidOperationException(message);
        await Task.Delay(25);
    }
}

static void WriteTestPng(string path, Color color)
{
    var pixels = new byte[]
    {
        color.B, color.G, color.R,
        color.B, color.G, color.R,
        color.B, color.G, color.R,
        color.B, color.G, color.R,
    };
    var bitmap = BitmapSource.Create(
        2,
        2,
        96,
        96,
        PixelFormats.Rgb24,
        null,
        pixels,
        6);
    var encoder = new PngBitmapEncoder();
    encoder.Frames.Add(BitmapFrame.Create(bitmap));
    using var stream = File.Create(path);
    encoder.Save(stream);
}

static void Assert(bool condition, string message)
{
    if (!condition)
        throw new InvalidOperationException(message);
}

sealed class FakeInspectionBackend(string overlayPath, string routeMapPath)
    : IInspectionBackend
{
    public string DisplayName => "测试检测后端";
    public int CallCount { get; private set; }
    public InspectionBackendRequest? LastRequest { get; private set; }
    public List<string> RequestedImagePaths { get; } = [];

    public async Task<InspectionBackendResult> InspectAsync(
        InspectionBackendRequest request,
        string outputRoot,
        CancellationToken cancellationToken = default)
    {
        CallCount++;
        LastRequest = request;
        if (!string.IsNullOrWhiteSpace(request.ImagePath))
        {
            RequestedImagePaths.Add(
                Path.GetFileName(request.ImagePath));
        }
        await Task.Delay(15, cancellationToken);
        return new InspectionBackendResult(
            "NG",
            "BROKEN",
            "测试断胶",
            1,
            [4],
            overlayPath,
            null,
            "",
            routeMapPath);
    }
}

sealed class FakeIndustrialPcSignalSender : IIndustrialPcSignalSender
{
    public string DisplayName => "测试工控机信号接口";
    public bool IsConfigured => true;
    public int FailCount { get; private set; }
    public WorkpieceReviewContext? LastContext { get; private set; }

    public Task SendWorkpieceFailedAsync(
        WorkpieceReviewContext context,
        CancellationToken cancellationToken = default)
    {
        FailCount++;
        LastContext = context;
        return Task.CompletedTask;
    }
}
