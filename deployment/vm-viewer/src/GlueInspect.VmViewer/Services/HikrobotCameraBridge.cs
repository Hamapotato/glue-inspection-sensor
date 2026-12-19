using System.Buffers.Binary;
using System.Diagnostics;
using System.IO;
using System.Text;
using GlueInspect.VmViewer.Models;

namespace GlueInspect.VmViewer.Services;

/// <summary>相机采集会话模式，对应 camera_mvs_bridge.py 的运行方式。</summary>
public enum CameraCaptureMode
{
    SoftwareSingle,
    Continuous,
    ExternalLine2,
    LineMonitor,
}

/// <summary>工控机 Line2 外部触发方式。</summary>
public enum CameraTriggerActivation
{
    RisingEdge,
}

/// <summary>
/// 读取 Python 采集桥输出的 GLUE 帧并直接转换为 MemoryImage。
/// 协议与 host-app 的 Camera 命令管道一致，不创建临时图片。
/// </summary>
public static class CameraMemoryFrameProtocol
{
    private const int HeaderSize = 16;
    private const int MaxImageSide = 16384;
    private static ReadOnlySpan<byte> Magic => "GLUE"u8;

    public static async ValueTask<MemoryImage?> ReadAsync(
        Stream stream,
        CancellationToken cancellationToken = default)
    {
        var header = new byte[HeaderSize];
        var first = await stream.ReadAsync(
            header.AsMemory(0, 1),
            cancellationToken);
        if (first == 0)
            return null;
        await stream.ReadExactlyAsync(
            header.AsMemory(1),
            cancellationToken);
        if (!header.AsSpan(0, 4).SequenceEqual(Magic))
            throw new InvalidDataException("相机帧magic不是GLUE");

        var width = ReadUInt32(header.AsSpan(4, 4), "宽度");
        var height = ReadUInt32(header.AsSpan(8, 4), "高度");
        var length = ReadUInt32(header.AsSpan(12, 4), "像素长度");
        if (width <= 0
            || height <= 0
            || width > MaxImageSide
            || height > MaxImageSide)
        {
            throw new InvalidDataException(
                $"相机帧尺寸非法：{width}x{height}");
        }
        var expected = checked(width * height);
        if (length != expected)
        {
            throw new InvalidDataException(
                $"相机帧长度非法：{length}，期望{expected}");
        }

        var pixels = new byte[length];
        await stream.ReadExactlyAsync(pixels, cancellationToken);
        return new MemoryImage(
            width,
            height,
            width,
            1,
            pixels);
    }

    private static int ReadUInt32(ReadOnlySpan<byte> value, string name)
    {
        var parsed = BinaryPrimitives.ReadUInt32LittleEndian(value);
        if (parsed > int.MaxValue)
            throw new InvalidDataException($"相机帧{name}超出范围：{parsed}");
        return (int)parsed;
    }
}

/// <summary>构造海康 SDK 采集桥进程参数并启动进程。</summary>
public sealed class HikrobotCameraBridge(ViewerOptions options)
{
    public Process Start(
        CameraCaptureMode mode,
        CameraTriggerActivation activation,
        bool monitorLine = false)
    {
        var startInfo = CreateStartInfo(
            mode,
            activation,
            monitorLine);
        var process = new Process
        {
            StartInfo = startInfo,
            EnableRaisingEvents = true,
        };
        if (!process.Start())
            throw new InvalidOperationException("无法启动海康相机采集进程。");
        return process;
    }

    public ProcessStartInfo CreateStartInfo(
        CameraCaptureMode mode,
        CameraTriggerActivation activation,
        bool monitorLine = false)
    {
        var workspace = options.WorkspaceRoot
            ?? WorkspaceLocator.Find()
            ?? throw new DirectoryNotFoundException(
                "找不到仓库根目录；请通过 --workspace 指定。");
        var script = Path.Combine(
            workspace,
            "scripts",
            "camera_mvs_bridge.py");
        if (!File.Exists(script))
            throw new FileNotFoundException("找不到海康相机采集桥。", script);

        var startInfo = new ProcessStartInfo
        {
            FileName = options.PythonExecutable,
            WorkingDirectory = workspace,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        // Python 桥统一输出 UTF-8；必须与 Process 的解码编码保持一致。
        startInfo.StandardErrorEncoding = new UTF8Encoding(
            encoderShouldEmitUTF8Identifier: false);
        foreach (var argument in options.PythonPrefixArguments)
            startInfo.ArgumentList.Add(argument);
        foreach (var argument in new[]
                 {
                     script,
                     "--mode",
                     mode switch
                     {
                         CameraCaptureMode.SoftwareSingle => "software-once",
                         CameraCaptureMode.Continuous => "continuous",
                         CameraCaptureMode.ExternalLine2 => "external",
                         CameraCaptureMode.LineMonitor => "line-monitor",
                         _ => throw new ArgumentOutOfRangeException(
                             nameof(mode)),
                     },
                     "--device",
                     options.CameraDevice.ToString(),
                     "--fps",
                     options.CameraFramesPerSecond.ToString(
                         System.Globalization.CultureInfo.InvariantCulture),
                     "--activation",
                     activation.ToString(),
                     "--sample-ms",
                     options.CameraLineSampleMilliseconds.ToString(),
                 })
        {
            startInfo.ArgumentList.Add(argument);
        }
        if (monitorLine)
            startInfo.ArgumentList.Add("--monitor-line");
        if (options.CameraExposureMicroseconds is { } exposure)
        {
            startInfo.ArgumentList.Add("--exposure-us");
            startInfo.ArgumentList.Add(
                exposure.ToString(
                    System.Globalization.CultureInfo.InvariantCulture));
        }
        if (options.CameraGainDb is { } gain)
        {
            startInfo.ArgumentList.Add("--gain-db");
            startInfo.ArgumentList.Add(
                gain.ToString(
                    System.Globalization.CultureInfo.InvariantCulture));
        }
        if (!string.IsNullOrWhiteSpace(options.CameraSdkPath))
        {
            startInfo.ArgumentList.Add("--sdk");
            startInfo.ArgumentList.Add(options.CameraSdkPath);
        }
        startInfo.Environment["PYTHONIOENCODING"] = "utf-8";
        startInfo.Environment["PYTHONUTF8"] = "1";
        return startInfo;
    }
}
