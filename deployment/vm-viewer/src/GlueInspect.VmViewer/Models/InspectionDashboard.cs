namespace GlueInspect.VmViewer.Models;

/// <summary>
/// 生产界面结果墙中的一个检测结果。
/// 按当前工件轮次累计，人工确认通过或手动清理时清零。
/// </summary>
public sealed record ResultMarker(string Verdict)
{
    public string DisplayText => Verdict switch
    {
        "OK" => "OK",
        "NG" => "NG",
        _ => "未知",
    };
}

/// <summary>一种缺陷类型在本轮结果中的出现次数。</summary>
public sealed record DefectTypeCount(int TypeCode, int Count)
{
    public string DisplayName => TypeCode switch
    {
        0 => "类型未提供",
        _ when DefectTypeCatalog.IsKnown(TypeCode) =>
            DefectTypeCatalog.DisplayName(TypeCode),
        _ => $"未知缺陷 #{TypeCode}",
    };

    public string CountText => $"×{Count}";
}

/// <summary>
/// 单帧结果累计器，不依赖 WPF。
/// UNKNOWN 计入总帧数但不计为成功，避免未知结果从成功率分母中静默消失。
/// </summary>
public sealed class InspectionStatistics
{
    private readonly Dictionary<int, int> _defectCounts = [];

    public long TotalFrames { get; private set; }
    public long OkFrames { get; private set; }
    public long NgFrames { get; private set; }
    public long UnknownFrames { get; private set; }
    public long TotalFlaws { get; private set; }

    public double SuccessRate =>
        TotalFrames == 0 ? 0 : OkFrames / (double)TotalFrames;

    public IReadOnlyList<DefectTypeCount> DefectCounts =>
        _defectCounts
            .Where(pair => pair.Value > 0)
            .OrderByDescending(pair => pair.Value)
            .ThenBy(pair => pair.Key == 0 ? int.MaxValue : pair.Key)
            .Select(pair => new DefectTypeCount(pair.Key, pair.Value))
            .ToArray();

    public void Record(
        string verdict,
        IReadOnlyList<int> defectTypes,
        int flawCount)
    {
        var normalized = verdict.Trim().ToUpperInvariant();
        TotalFrames++;
        switch (normalized)
        {
            case "OK":
                OkFrames++;
                break;
            case "NG":
                NgFrames++;
                break;
            default:
                UnknownFrames++;
                break;
        }

        var providedTypes = Math.Max(0, defectTypes.Count);
        var reportedFlaws = Math.Max(0, flawCount);
        TotalFlaws += Math.Max(reportedFlaws, providedTypes);

        var supplied = 0;
        foreach (var defectType in defectTypes)
        {
            var key = defectType > 0 ? defectType : 0;
            _defectCounts[key] = _defectCounts.GetValueOrDefault(key) + 1;
            supplied++;
        }

        var undeclared = Math.Max(0, reportedFlaws - supplied);
        if (undeclared > 0)
        {
            _defectCounts[0] = _defectCounts.GetValueOrDefault(0) + undeclared;
        }
    }

    /// <summary>清空当前工件轮次的矩阵统计，用于人工确认通过或手动清理。</summary>
    public void Reset()
    {
        TotalFrames = 0;
        OkFrames = 0;
        NgFrames = 0;
        UnknownFrames = 0;
        TotalFlaws = 0;
        _defectCounts.Clear();
    }
}
