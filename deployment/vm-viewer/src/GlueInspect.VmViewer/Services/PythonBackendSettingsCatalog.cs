using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;

namespace GlueInspect.VmViewer.Services;

/// <summary>
/// 从 Python 配置定义入口读取后台参数字段。业务默认值只在
/// configs/default.yaml 中维护，WPF 不在源码中复制阈值。
/// </summary>
public sealed class PythonBackendSettingsCatalog(ViewerOptions options)
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        PropertyNameCaseInsensitive = true,
    };

    public async Task<BackendSettingsSchema> LoadAsync(
        CancellationToken cancellationToken = default)
    {
        var workspace = options.WorkspaceRoot
            ?? WorkspaceLocator.Find()
            ?? throw new DirectoryNotFoundException(
                "找不到仓库根目录；请通过 --workspace 指定。");
        var script = Path.Combine(
            workspace,
            "scripts",
            "backend_settings.py");
        if (!File.Exists(script))
            throw new FileNotFoundException("找不到后台参数定义脚本。", script);

        var startInfo = new ProcessStartInfo
        {
            FileName = options.PythonExecutable,
            WorkingDirectory = workspace,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        foreach (var argument in options.PythonPrefixArguments)
            startInfo.ArgumentList.Add(argument);
        startInfo.ArgumentList.Add(script);
        startInfo.ArgumentList.Add("--schema");
        startInfo.Environment["PYTHONIOENCODING"] = "utf-8";

        using var process = new Process { StartInfo = startInfo };
        if (!process.Start())
            throw new InvalidOperationException("无法启动后台参数定义入口。");

        var standardOutputTask = process.StandardOutput.ReadToEndAsync(
            CancellationToken.None);
        var standardErrorTask = process.StandardError.ReadToEndAsync(
            CancellationToken.None);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(
            cancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(30));
        try
        {
            await process.WaitForExitAsync(timeout.Token);
        }
        catch (OperationCanceledException)
        {
            TryKill(process);
            if (cancellationToken.IsCancellationRequested)
                throw;
            throw new TimeoutException("读取后台参数定义超过 30 秒。");
        }

        var standardOutput = await standardOutputTask;
        var standardError = await standardErrorTask;
        if (process.ExitCode != 0)
        {
            var detail = string.IsNullOrWhiteSpace(standardError)
                ? standardOutput
                : standardError;
            throw new InvalidOperationException(
                $"读取后台参数定义失败，退出码 {process.ExitCode}："
                + detail.Trim());
        }
        return ParseSchema(standardOutput);
    }

    public static BackendSettingsSchema ParseSchema(string json)
    {
        var schema = JsonSerializer.Deserialize<BackendSettingsSchema>(
            json,
            JsonOptions)
            ?? throw new InvalidDataException("后台参数定义为空。");
        if (schema.SchemaVersion != 1)
        {
            throw new InvalidDataException(
                $"不支持的后台参数定义版本 {schema.SchemaVersion}。");
        }
        if (schema.Groups.Count == 0)
            throw new InvalidDataException("后台参数定义没有字段。");

        var keys = new HashSet<string>(StringComparer.Ordinal);
        foreach (var group in schema.Groups)
        {
            foreach (var parameter in group.Parameters)
            {
                if (!keys.Add(parameter.Key))
                {
                    throw new InvalidDataException(
                        $"后台参数键重复：{parameter.Key}");
                }
                if (!double.IsFinite(parameter.DefaultValue)
                    || !double.IsFinite(parameter.Minimum)
                    || !double.IsFinite(parameter.Maximum)
                    || parameter.Minimum > parameter.Maximum
                    || parameter.DefaultValue < parameter.Minimum
                    || parameter.DefaultValue > parameter.Maximum)
                {
                    throw new InvalidDataException(
                        $"后台参数范围或默认值非法：{parameter.Key}");
                }
            }
        }
        return schema;
    }

    private static void TryKill(Process process)
    {
        try
        {
            if (!process.HasExited)
                process.Kill(entireProcessTree: true);
        }
        catch (Exception ex) when (
            ex is InvalidOperationException
                or System.ComponentModel.Win32Exception)
        {
        }
    }
}
