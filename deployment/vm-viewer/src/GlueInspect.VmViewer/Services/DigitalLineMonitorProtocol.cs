using System.Globalization;
using System.IO;
using GlueInspect.VmViewer.Models;

namespace GlueInspect.VmViewer.Services;

/// <summary>解析 camera_mvs_bridge.py 的 LINE 数字状态采样行。</summary>
public static class DigitalLineMonitorProtocol
{
    public static bool TryParse(
        string line,
        out DigitalLineSample? sample)
    {
        sample = null;
        if (!line.StartsWith("LINE|", StringComparison.Ordinal))
            return false;
        try
        {
            sample = Parse(line);
            return true;
        }
        catch (InvalidDataException)
        {
            return false;
        }
    }

    public static async ValueTask<DigitalLineSample?> ReadAsync(
        StreamReader reader,
        CancellationToken cancellationToken = default)
    {
        var line = await reader.ReadLineAsync(cancellationToken);
        return line is null ? null : Parse(line);
    }

    public static DigitalLineSample Parse(string line)
    {
        var fields = line.Split('|');
        if (fields.Length != 3
            || !string.Equals(fields[0], "LINE", StringComparison.Ordinal)
            || !long.TryParse(
                fields[1],
                NumberStyles.None,
                CultureInfo.InvariantCulture,
                out var timestamp)
            || timestamp < 0
            || fields[2] is not ("0" or "1"))
        {
            throw new InvalidDataException($"未知的线路状态采样：{line}");
        }

        return new DigitalLineSample(
            timestamp,
            fields[2] == "1");
    }
}
