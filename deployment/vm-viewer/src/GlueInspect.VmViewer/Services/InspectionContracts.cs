using GlueInspect.VmViewer.Models;

namespace GlueInspect.VmViewer.Services;

/// <summary>一次检测输入的来源描述。</summary>
public sealed record InspectionBackendRequest(
    string DisplayName,
    string? ImagePath,
    MemoryImage? CameraImage = null,
    string? TemplatePath = null);

/// <summary>自研检测后端的统一输出，不绑定 Python 或特定相机 SDK。</summary>
public sealed record InspectionBackendResult(
    string Verdict,
    string VerdictCode,
    string Message,
    int FlawCount,
    IReadOnlyList<int> DefectTypes,
    string OverlayPath,
    string? RouteMapPath,
    string Diagnostics = "",
    string? AuxiliaryImagePath = null);

/// <summary>控制端与缺陷检测算法之间的可替换接口。</summary>
public interface IInspectionBackend
{
    string DisplayName { get; }

    Task<InspectionBackendResult> InspectAsync(
        InspectionBackendRequest request,
        string outputRoot,
        CancellationToken cancellationToken = default);
}

/// <summary>相机采集帧。后续 SDK 适配器直接返回统一的内存图像。</summary>
public sealed record CapturedCameraFrame(
    string FrameName,
    MemoryImage Image,
    long TimestampUnixMs);

/// <summary>
/// 相机图像源接口。当前版本只冻结契约，不伪造已连接相机。
/// 后续可在此接口后接入海康 MVS 或其他相机 SDK。
/// </summary>
public interface ICameraImageSource : IAsyncDisposable
{
    string DisplayName { get; }
    bool IsConfigured { get; }

    Task<CapturedCameraFrame> CaptureAsync(
        CancellationToken cancellationToken = default);
}

/// <summary>未配置相机 SDK 时的显式占位实现。</summary>
public sealed class NotConfiguredCameraImageSource : ICameraImageSource
{
    public string DisplayName => "相机图像源（行业 SDK 接口已预留）";
    public bool IsConfigured => false;

    public Task<CapturedCameraFrame> CaptureAsync(
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException(
            "尚未配置相机 SDK；请实现 ICameraImageSource 后再采集相机图像。");

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}
