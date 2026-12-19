using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;

namespace GlueInspect.VmViewer.Services;

/// <summary>调用仓库内自研路线边缘对检测脚本的单帧后端。</summary>
public sealed class PythonRouteInspectionBackend : IInspectionBackend
{
    private readonly ViewerOptions _options;
    private readonly BackendSettingsStore _settingsStore;

    public PythonRouteInspectionBackend(
        ViewerOptions options,
        BackendSettingsStore? settingsStore = null)
    {
        _options = options;
        _settingsStore = settingsStore ?? new BackendSettingsStore();
    }

    public string DisplayName => "自研总体胶路边缘对检测（Python 后端）";

    public async Task<InspectionBackendResult> InspectAsync(
        InspectionBackendRequest request,
        string outputRoot,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(request.ImagePath))
        {
            throw new NotSupportedException(
                "当前 Python 后端只支持磁盘图像路径；相机内存帧需先实现"
                + "对应的 GlueSegmenter 推理适配。");
        }
        if (!File.Exists(request.ImagePath))
            throw new FileNotFoundException("输入图像不存在。", request.ImagePath);

        var workspace = _options.WorkspaceRoot
            ?? WorkspaceLocator.Find()
            ?? throw new DirectoryNotFoundException(
                "找不到仓库根目录；请通过 --workspace 指定。");
        var script = Path.Combine(
            workspace,
            "scripts",
            "inspect_route_frame.py");
        if (!File.Exists(script))
            throw new FileNotFoundException("找不到单帧检测脚本。", script);

        Directory.CreateDirectory(outputRoot);
        var frameDirectory = Path.Combine(
            outputRoot,
            DateTime.Now.ToString("yyyyMMdd-HHmmssfff", CultureInfo.InvariantCulture)
            + "-"
            + Guid.NewGuid().ToString("N")[..8]);

        var startInfo = new ProcessStartInfo
        {
            FileName = _options.PythonExecutable,
            WorkingDirectory = workspace,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (var argument in _options.PythonPrefixArguments)
            startInfo.ArgumentList.Add(argument);
        foreach (var argument in new[]
                 {
                     script,
                     "--image",
                     request.ImagePath,
                     "--out",
                     frameDirectory,
                 })
        {
            startInfo.ArgumentList.Add(argument);
        }
        if (!string.IsNullOrWhiteSpace(request.TemplatePath))
        {
            startInfo.ArgumentList.Add("--template");
            startInfo.ArgumentList.Add(request.TemplatePath);
        }
        if (_settingsStore.HasSavedSettings)
        {
            startInfo.ArgumentList.Add("--settings-json");
            startInfo.ArgumentList.Add(_settingsStore.SettingsPath);
        }
        startInfo.Environment["PYTHONIOENCODING"] = "utf-8";

        using var process = new Process { StartInfo = startInfo };
        if (!process.Start())
            throw new InvalidOperationException("无法启动自研检测后端。");

        var standardOutputTask = process.StandardOutput.ReadToEndAsync(
            CancellationToken.None);
        var standardErrorTask = process.StandardError.ReadToEndAsync(
            CancellationToken.None);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(
            cancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(120));
        try
        {
            await process.WaitForExitAsync(timeout.Token);
        }
        catch (OperationCanceledException)
        {
            TryKill(process);
            if (cancellationToken.IsCancellationRequested)
                throw;
            throw new TimeoutException("自研检测后端运行超过 120 秒。");
        }
        finally
        {
            TryKillIfRunning(process);
        }

        var standardOutput = await standardOutputTask;
        var standardError = await standardErrorTask;
        if (process.ExitCode != 0)
        {
            var detail = string.IsNullOrWhiteSpace(standardError)
                ? standardOutput
                : standardError;
            throw new InvalidOperationException(
                $"自研检测后端退出码 {process.ExitCode}：{detail.Trim()}");
        }

        var resultPath = Path.Combine(frameDirectory, "result.json");
        if (!File.Exists(resultPath))
            throw new InvalidDataException("检测后端未生成 result.json。");

        using var document = JsonDocument.Parse(
            await File.ReadAllTextAsync(resultPath, cancellationToken));
        var root = document.RootElement;
        var overlay = Path.Combine(
            frameDirectory,
            ReadRequiredString(root, "overlay"));
        var routeMap = Path.Combine(
            frameDirectory,
            ReadRequiredString(root, "route_map"));
        if (!File.Exists(overlay) || !File.Exists(routeMap))
            throw new InvalidDataException("检测后端结果图不完整。");

        var defectTypes = new List<int>();
        if (root.TryGetProperty("defect_types", out var defectElement)
            && defectElement.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in defectElement.EnumerateArray())
                defectTypes.Add(item.GetInt32());
        }

        return new InspectionBackendResult(
            ReadRequiredString(root, "verdict").ToUpperInvariant(),
            ReadRequiredString(root, "verdict_code"),
            root.TryGetProperty("message", out var message)
                ? message.GetString() ?? ""
                : "",
            root.TryGetProperty("flaw_count", out var flawCount)
                ? flawCount.GetInt32()
                : defectTypes.Count,
            defectTypes,
            overlay,
            routeMap);
    }

    private static string ReadRequiredString(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out var property)
            || property.ValueKind != JsonValueKind.String
            || string.IsNullOrWhiteSpace(property.GetString()))
        {
            throw new InvalidDataException($"检测结果缺少字段：{name}");
        }
        return property.GetString()!;
    }

    private static void TryKillIfRunning(Process process)
    {
        try
        {
            if (!process.HasExited)
                TryKill(process);
        }
        catch (InvalidOperationException)
        {
        }
    }

    private static void TryKill(Process process)
    {
        try
        {
            process.Kill(entireProcessTree: true);
        }
        catch (Exception ex) when (
            ex is InvalidOperationException
                or System.ComponentModel.Win32Exception)
        {
        }
    }
}

/// <summary>从当前目录或程序目录向上查找仓库根目录。</summary>
public static class WorkspaceLocator
{
    public static string? Find()
    {
        foreach (var start in new[]
                 {
                     AppContext.BaseDirectory,
                     Directory.GetCurrentDirectory(),
                 })
        {
            var directory = new DirectoryInfo(Path.GetFullPath(start));
            while (directory is not null)
            {
                if (File.Exists(Path.Combine(
                        directory.FullName,
                        "scripts",
                        "inspect_route_frame.py"))
                    && File.Exists(Path.Combine(
                        directory.FullName,
                        "configs",
                        "default.yaml")))
                {
                    return directory.FullName;
                }
                directory = directory.Parent;
            }
        }
        return null;
    }
}
