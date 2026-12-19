namespace GlueInspect.VmViewer.Models;

/// <summary>
/// 后台参数页持久化的本机设置。参数键与 configs/default.yaml 保持一一对应，
/// Python 后端在每次检测前读取该文件并执行独立校验。
/// </summary>
public sealed record BackendSettingsSnapshot
{
    public int SchemaVersion { get; init; } = 1;
    public string? ModelPath { get; init; }
    public bool PoseCorrectionEnabled { get; init; } = true;
    public Dictionary<string, double> Values { get; init; } =
        new(StringComparer.Ordinal);
}
