using System.IO;
using System.Text.Json;
using GlueInspect.VmViewer.Models;

namespace GlueInspect.VmViewer.Services;

/// <summary>
/// 将后台模型路径和边缘对检测参数保存到当前 Windows 用户配置目录。
/// 不写入仓库、检测结果或 NG 历史目录。
/// </summary>
public sealed class BackendSettingsStore
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        PropertyNameCaseInsensitive = true,
        WriteIndented = true,
    };

    public BackendSettingsStore(string? settingsPath = null)
    {
        SettingsPath = string.IsNullOrWhiteSpace(settingsPath)
            ? GetDefaultSettingsPath()
            : Path.GetFullPath(settingsPath);
    }

    public string SettingsPath { get; }

    public bool HasSavedSettings => File.Exists(SettingsPath);

    public async Task<BackendSettingsSnapshot?> LoadAsync(
        CancellationToken cancellationToken = default)
    {
        if (!File.Exists(SettingsPath))
            return null;

        var json = await File.ReadAllTextAsync(
            SettingsPath,
            cancellationToken);
        var snapshot = JsonSerializer.Deserialize<BackendSettingsSnapshot>(
            json,
            JsonOptions);
        if (snapshot is null)
            throw new InvalidDataException("后台参数文件内容为空。");
        if (snapshot.SchemaVersion != 1)
        {
            throw new InvalidDataException(
                $"不支持的后台参数版本 {snapshot.SchemaVersion}。");
        }
        if (snapshot.Values is null)
            throw new InvalidDataException("后台参数文件缺少 values。");

        return snapshot with
        {
            Values = snapshot.Values
                .OrderBy(item => item.Key, StringComparer.Ordinal)
                .ToDictionary(
                    item => item.Key,
                    item => item.Value,
                    StringComparer.Ordinal),
        };
    }

    public async Task SaveAsync(
        BackendSettingsSnapshot snapshot,
        CancellationToken cancellationToken = default)
    {
        if (snapshot.SchemaVersion != 1)
            throw new InvalidDataException("后台参数版本必须为 1。");

        var directory = Path.GetDirectoryName(SettingsPath);
        if (!string.IsNullOrWhiteSpace(directory))
            Directory.CreateDirectory(directory);

        var normalized = snapshot with
        {
            ModelPath = string.IsNullOrWhiteSpace(snapshot.ModelPath)
                ? null
                : Path.GetFullPath(snapshot.ModelPath.Trim()),
            Values = snapshot.Values
                .OrderBy(item => item.Key, StringComparer.Ordinal)
                .ToDictionary(
                    item => item.Key,
                    item => item.Value,
                    StringComparer.Ordinal),
        };
        var json = JsonSerializer.Serialize(normalized, JsonOptions);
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
            "backend-settings.json");
    }
}
