namespace GlueInspect.VmViewer.Models;

/// <summary>海康输入线路 LineStatus 的一次数字采样，不代表实测电压。</summary>
public sealed record DigitalLineSample(
    long TimestampUnixMs,
    bool IsHigh);
