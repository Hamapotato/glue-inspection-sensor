namespace GlueInspect.VmViewer.Services;

/// <summary>一次工件级人工复判的结果摘要。</summary>
public sealed record WorkpieceReviewContext(
    string FolderPath,
    int TotalImages,
    int OkCount,
    int NgCount,
    int UnknownCount,
    int ErrorCount,
    DateTimeOffset ReviewedAt);

/// <summary>
/// 人工确认“不通过”后向工控机发送工件级信号。
/// 具体 TCP、PLC 变量或 DO 通道确定后实现本接口，界面和轮次流程无需修改。
/// </summary>
public interface IIndustrialPcSignalSender
{
    string DisplayName { get; }
    bool IsConfigured { get; }

    Task SendWorkpieceFailedAsync(
        WorkpieceReviewContext context,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// 通信方式尚未确定时的显式占位实现。调用仍通过接口进入，但不伪造已发送。
/// </summary>
public sealed class ReservedIndustrialPcSignalSender : IIndustrialPcSignalSender
{
    public string DisplayName => "工控机不通过信号接口（尚未配置发送通道）";
    public bool IsConfigured => false;

    public Task SendWorkpieceFailedAsync(
        WorkpieceReviewContext context,
        CancellationToken cancellationToken = default) =>
        Task.CompletedTask;
}
