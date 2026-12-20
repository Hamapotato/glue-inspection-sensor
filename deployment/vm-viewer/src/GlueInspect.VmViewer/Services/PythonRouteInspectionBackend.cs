using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using GlueInspect.VmViewer.Models;

namespace GlueInspect.VmViewer.Services;

/// <summary>按模板输入选择掩膜识别或总体胶路检测脚本的单帧后端。</summary>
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

    public string DisplayName => "胶条分割与总体胶路检测（ONNX）";

    public async Task<InspectionBackendResult> InspectAsync(
        InspectionBackendRequest request,
        string outputRoot,
        CancellationToken cancellationToken = default)
    {
        var cameraImage = request.CameraImage;
        if (cameraImage is null && string.IsNullOrWhiteSpace(request.ImagePath))
        {
            throw new ArgumentException(
                "检测请求必须提供图像路径或相机内存帧。",
                nameof(request));
        }
        if (cameraImage is null && !File.Exists(request.ImagePath))
            throw new FileNotFoundException("输入图像不存在。", request.ImagePath);
        if (cameraImage is not null)
            ValidateCameraImage(cameraImage);

        var workspace = _options.WorkspaceRoot
            ?? WorkspaceLocator.Find()
            ?? throw new DirectoryNotFoundException(
                "找不到仓库根目录；请通过 --workspace 指定。");
        var useRouteInspection = !string.IsNullOrWhiteSpace(
            request.TemplatePath);
        if (useRouteInspection && cameraImage is not null)
        {
            throw new NotSupportedException(
                "总体胶路检测当前只支持文件夹图片；相机内存帧请使用无模板识别模式。");
        }
        if (useRouteInspection && !File.Exists(request.TemplatePath))
            throw new FileNotFoundException(
                "总体胶路模板图片不存在。",
                request.TemplatePath);

        var script = Path.Combine(
            workspace,
            "scripts",
            useRouteInspection
                ? "inspect_route_frame.py"
                : "inspect_bf2_mask_frame.py");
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
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
            RedirectStandardInput = cameraImage is not null,
        };
        foreach (var argument in _options.PythonPrefixArguments)
            startInfo.ArgumentList.Add(argument);
        startInfo.ArgumentList.Add(script);
        if (cameraImage is null)
        {
            foreach (var argument in new[]
                     {
                         "--image",
                         request.ImagePath!,
                         "--out",
                         frameDirectory,
                     })
                startInfo.ArgumentList.Add(argument);
            if (useRouteInspection)
            {
                startInfo.ArgumentList.Add("--template");
                startInfo.ArgumentList.Add(request.TemplatePath!);
            }
        }
        else
        {
            var pixelFormat = cameraImage.PixelFormatCode switch
            {
                1 => "mono8",
                2 => "rgb24",
                _ => throw new InvalidDataException(
                    $"不支持的相机像素格式：{cameraImage.PixelFormatCode}"),
            };
            foreach (var argument in new[]
                     {
                         "--memory-stdin",
                         "--out",
                         frameDirectory,
                         "--width",
                         cameraImage.Width.ToString(CultureInfo.InvariantCulture),
                         "--height",
                         cameraImage.Height.ToString(CultureInfo.InvariantCulture),
                         "--stride",
                         cameraImage.Stride.ToString(CultureInfo.InvariantCulture),
                         "--pixel-format",
                         pixelFormat,
                     })
                startInfo.ArgumentList.Add(argument);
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
            if (cameraImage is not null)
            {
                await process.StandardInput.BaseStream.WriteAsync(
                    cameraImage.Pixels,
                    timeout.Token);
                process.StandardInput.BaseStream.Close();
            }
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
        var routeMap = ReadOptionalImagePath(root, "route_map", frameDirectory);
        var auxiliaryImage = ReadOptionalImagePath(
            root,
            "auxiliary_image",
            frameDirectory);
        if (!File.Exists(overlay)
            || routeMap is not null && !File.Exists(routeMap)
            || auxiliaryImage is not null && !File.Exists(auxiliaryImage))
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
            routeMap,
            root.TryGetProperty("diagnostics", out var diagnostics)
            && diagnostics.ValueKind == JsonValueKind.String
                ? diagnostics.GetString() ?? ""
                : "",
            auxiliaryImage);
    }

    private static void ValidateCameraImage(MemoryImage image)
    {
        if (image.Width <= 0 || image.Height <= 0)
            throw new InvalidDataException("相机帧宽高必须大于 0。");
        if (image.PixelFormatCode is not (1 or 2))
            throw new InvalidDataException(
                $"不支持的相机像素格式编码：{image.PixelFormatCode}。");
        var minimumStride = checked(image.Width * image.BytesPerPixel);
        if (image.Stride < minimumStride)
            throw new InvalidDataException(
                $"相机帧 stride={image.Stride} 小于最小行字节数 {minimumStride}。");
        var expectedLength = checked(image.Stride * image.Height);
        if (image.Pixels.Length != expectedLength)
            throw new InvalidDataException(
                $"相机帧字节数不匹配：实际 {image.Pixels.Length}，"
                + $"应为 {expectedLength}。");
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

    private static string? ReadOptionalImagePath(
        JsonElement root,
        string name,
        string frameDirectory)
    {
        if (!root.TryGetProperty(name, out var property)
            || property.ValueKind == JsonValueKind.Null)
            return null;
        if (property.ValueKind != JsonValueKind.String
            || string.IsNullOrWhiteSpace(property.GetString()))
            throw new InvalidDataException($"检测结果 {name} 字段格式无效。");
        return Path.Combine(frameDirectory, property.GetString()!);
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
