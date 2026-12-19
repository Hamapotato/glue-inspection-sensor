using System.IO;
using System.Text.Json;

namespace GlueInspect.VmViewer.Services;

/// <summary>输入控制区上次选择的总体模板和样本文件夹。</summary>
public sealed record InputSelectionSnapshot(
    string? TemplatePath,
    string? FolderPath);

/// <summary>
/// 把输入控制区的最近路径保存到当前 Windows 用户配置目录。
/// 路径只属于本机操作习惯，不写入仓库或检测结果目录。
/// </summary>
public sealed class InputSelectionStore
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        WriteIndented = true,
    };

    public InputSelectionStore(string? settingsPath = null)
    {
        SettingsPath = string.IsNullOrWhiteSpace(settingsPath)
            ? GetDefaultSettingsPath()
            : Path.GetFullPath(settingsPath);
    }

    public string SettingsPath { get; }

    public async Task<InputSelectionSnapshot> LoadAsync(
        CancellationToken cancellationToken = default)
    {
        if (!File.Exists(SettingsPath))
            return new InputSelectionSnapshot(null, null);
        var json = await File.ReadAllTextAsync(
            SettingsPath,
            cancellationToken);
        return JsonSerializer.Deserialize<InputSelectionSnapshot>(
                   json,
                   JsonOptions)
               ?? new InputSelectionSnapshot(null, null);
    }

    public async Task SaveAsync(
        InputSelectionSnapshot snapshot,
        CancellationToken cancellationToken = default)
    {
        var directory = Path.GetDirectoryName(SettingsPath);
        if (!string.IsNullOrWhiteSpace(directory))
            Directory.CreateDirectory(directory);

        var json = JsonSerializer.Serialize(snapshot, JsonOptions);
        var temporaryPath = $"{SettingsPath}.{Guid.NewGuid():N}.tmp";
        try
        {
            await File.WriteAllTextAsync(
                temporaryPath,
                json,
                cancellationToken);
            File.Move(temporaryPath, SettingsPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(temporaryPath))
                File.Delete(temporaryPath);
        }
    }

    private static string GetDefaultSettingsPath()
    {
        var localApplicationData = Environment.GetFolderPath(
            Environment.SpecialFolder.LocalApplicationData);
        if (string.IsNullOrWhiteSpace(localApplicationData))
            localApplicationData = AppContext.BaseDirectory;
        return Path.Combine(
            localApplicationData,
            "GlueInspect",
            "viewer-input-selections.json");
    }
}
