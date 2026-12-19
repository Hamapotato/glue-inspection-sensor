using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Windows;
using GlueInspect.VmViewer.Models;
using GlueInspect.VmViewer.Services;

namespace GlueInspect.VmViewer.ViewModels;

/// <summary>
/// 相机控制：电脑软件触发、电脑连续取景、工控机 Line2 外部触发。
/// 同一时刻只允许一个 SDK 子进程占用相机。
/// </summary>
public sealed class CameraControlViewModel : ObservableObject, IDisposable
{
    private readonly HikrobotCameraBridge _bridge;
    private readonly Func<
        MemoryImage,
        long,
        string,
        Task> _submitPreview;
    private readonly Func<
        CapturedCameraFrame,
        Task> _submitIndustrialFrame;
    private Process? _process;
    private CancellationTokenSource? _sessionCancellation;
    private Task? _pumpTask;
    private CameraCaptureMode? _activeMode;
    private CameraTriggerEdge _externalEdge = CameraTriggerEdge.RisingEdge;
    private string _status = "相机未启动；请选择电脑控制或工控机模式";
    private string _lastLog = "等待启动采集进程";
    private string _activeModeText = "空闲";
    private string _frameText = "0 帧";
    private long _receivedFrames;
    private bool _isActive;
    private bool _disposed;

    public CameraControlViewModel(
        ViewerOptions options,
        Func<MemoryImage, long, string, Task> submitPreview,
        Func<CapturedCameraFrame, Task> submitIndustrialFrame)
    {
        _bridge = new HikrobotCameraBridge(options);
        _submitPreview = submitPreview;
        _submitIndustrialFrame = submitIndustrialFrame;

        CaptureSingleCommand = new RelayCommand(
            () => _ = CaptureSingleAsync(),
            () => !IsActive);
        StartContinuousCommand = new RelayCommand(
            () => _ = StartStreamAsync(CameraCaptureMode.Continuous),
            () => !IsActive);
        StartIndustrialCommand = new RelayCommand(
            () => _ = StartStreamAsync(CameraCaptureMode.ExternalLine2),
            () => !IsActive);
        StopComputerCommand = new RelayCommand(
            () => _ = StopCurrentAsync("已停止相机采集"),
            () => _activeMode is CameraCaptureMode.Continuous
                or CameraCaptureMode.SoftwareSingle);
        StopIndustrialCommand = new RelayCommand(
            () => _ = StopCurrentAsync("已停止工控机触发接收"),
            () => _activeMode == CameraCaptureMode.ExternalLine2);
        ToggleExternalEdgeCommand = new RelayCommand(
            ToggleExternalEdge,
            () => !IsActive);
    }

    public RelayCommand CaptureSingleCommand { get; }
    public RelayCommand StartContinuousCommand { get; }
    public RelayCommand StartIndustrialCommand { get; }
    public RelayCommand StopComputerCommand { get; }
    public RelayCommand StopIndustrialCommand { get; }
    public RelayCommand ToggleExternalEdgeCommand { get; }

    public string Status
    {
        get => _status;
        private set => SetProperty(ref _status, value);
    }

    public string LastLog
    {
        get => _lastLog;
        private set => SetProperty(ref _lastLog, value);
    }

    public string ActiveModeText
    {
        get => _activeModeText;
        private set => SetProperty(ref _activeModeText, value);
    }

    public string FrameText
    {
        get => _frameText;
        private set => SetProperty(ref _frameText, value);
    }

    public string ExternalEdgeText => _externalEdge == CameraTriggerEdge.RisingEdge
        ? "工控机触发：PNP 上升沿"
        : "工控机触发：NPN 下降沿";

    public string ComputerModeHint => _activeMode == CameraCaptureMode.Continuous
        ? "连续取景中：当前帧只显示原图，不进入检测和结果统计"
        : "点击拍一帧或开始连续拍摄；连续画面只作取景预览";

    public string IndustrialModeHint =>
        "启动后持续等待 Line2 有效边沿；每帧在内存中排队送入检测入口";

    public bool IsActive
    {
        get => _isActive;
        private set
        {
            if (!SetProperty(ref _isActive, value))
                return;
            CaptureSingleCommand.Refresh();
            StartContinuousCommand.Refresh();
            StartIndustrialCommand.Refresh();
            StopComputerCommand.Refresh();
            StopIndustrialCommand.Refresh();
            ToggleExternalEdgeCommand.Refresh();
            RaisePropertyChanged(nameof(ComputerModeHint));
        }
    }

    public async Task CaptureSingleAsync()
    {
        if (IsActive)
            return;
        await RunOneShotAsync();
    }

    public async Task StartStreamAsync(CameraCaptureMode mode)
    {
        if (IsActive || mode == CameraCaptureMode.SoftwareSingle)
            return;
        await StopProcessOnlyAsync();

        try
        {
            var process = _bridge.Start(mode, _externalEdge);
            var cancellation = new CancellationTokenSource();
            _process = process;
            _sessionCancellation = cancellation;
            _activeMode = mode;
            _receivedFrames = 0;
            IsActive = true;
            ActiveModeText = mode == CameraCaptureMode.Continuous
                ? "电脑控制 · 连续拍摄"
                : "工控机模式 · 等待 Line2 触发";
            FrameText = "0 帧";
            Status = mode == CameraCaptureMode.Continuous
                ? "正在启动连续取景"
                : "正在启动外部触发并进入等待状态";
            LastLog = "采集进程已启动";
            _pumpTask = RunStreamSessionAsync(
                process,
                mode,
                cancellation);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            IsActive = false;
            ActiveModeText = "空闲";
            Status = $"相机启动失败：{ex.Message}";
            LastLog = ex.Message;
        }
    }

    public async Task StopCurrentAsync(string finalStatus)
    {
        await StopProcessOnlyAsync();
        ActiveModeText = "空闲";
        Status = finalStatus;
    }

    private async Task RunOneShotAsync()
    {
        await StopProcessOnlyAsync();
        Process? process = null;
        CancellationTokenSource? cancellation = null;
        try
        {
            process = _bridge.Start(
                CameraCaptureMode.SoftwareSingle,
                _externalEdge);
            cancellation = new CancellationTokenSource();
            _process = process;
            _sessionCancellation = cancellation;
            _activeMode = CameraCaptureMode.SoftwareSingle;
            IsActive = true;
            ActiveModeText = "电脑控制 · 拍摄一帧";
            Status = "正在发送软件触发并等待一帧";
            LastLog = "采集进程已启动";
            await PumpSessionAsync(
                process,
                CameraCaptureMode.SoftwareSingle,
                cancellation.Token);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"拍摄一帧失败：{ex.Message}";
            LastLog = ex.Message;
        }
        finally
        {
            await ClearFinishedSessionAsync(process, cancellation);
            ActiveModeText = "空闲";
        }
    }

    private async Task RunStreamSessionAsync(
        Process process,
        CameraCaptureMode mode,
        CancellationTokenSource cancellation)
    {
        try
        {
            await PumpSessionAsync(
                process,
                mode,
                cancellation.Token);
        }
        finally
        {
            await ClearFinishedSessionAsync(
                process,
                cancellation);
            RunOnUi(() =>
            {
                if (_process is null)
                    ActiveModeText = "空闲";
            });
        }
    }

    private async Task PumpSessionAsync(
        Process process,
        CameraCaptureMode mode,
        CancellationToken cancellationToken)
    {
        var stderrTask = ReadLogsAsync(
            process.StandardError,
            cancellationToken);
        try
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                var image = await CameraMemoryFrameProtocol
                    .ReadAsync(
                        process.StandardOutput.BaseStream,
                        cancellationToken)
                    .ConfigureAwait(false);
                if (image is null)
                    break;
                var timestamp = DateTimeOffset.UtcNow
                    .ToUnixTimeMilliseconds();
                _receivedFrames++;
                var frameCount = _receivedFrames;
                RunOnUi(() =>
                {
                    FrameText =
                        $"{frameCount} 帧 · {image.Width}×{image.Height} "
                        + image.PixelFormatText;
                });

                if (mode == CameraCaptureMode.ExternalLine2)
                {
                    await _submitIndustrialFrame(
                        new CapturedCameraFrame(
                            $"mvs-external-{frameCount}",
                            image,
                            timestamp)).ConfigureAwait(false);
                }
                else
                {
                    var label = mode == CameraCaptureMode.Continuous
                        ? "电脑连续拍摄"
                        : "电脑软件触发";
                    await _submitPreview(
                        image,
                        timestamp,
                        $"{label} · 第 {frameCount} 帧")
                        .ConfigureAwait(false);
                }
            }

            await process.WaitForExitAsync(
                cancellationToken).ConfigureAwait(false);
            var logs = await stderrTask.ConfigureAwait(false);
            if (!cancellationToken.IsCancellationRequested)
            {
                var exitCode = process.ExitCode;
                RunOnUi(() =>
                {
                    if (mode == CameraCaptureMode.SoftwareSingle
                        && exitCode == 0)
                    {
                        Status = "软件触发完成，已收回一帧并显示原图";
                    }
                    else if (exitCode != 0)
                    {
                        Status =
                            $"相机采集进程异常退出，退出码 {exitCode}："
                            + logs;
                    }
                    else
                    {
                        Status = "相机采集进程已经结束";
                    }
                });
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            RunOnUi(() =>
            {
                Status = $"相机采集失败：{ex.Message}";
                try
                {
                    if (!process.HasExited)
                        process.Kill(entireProcessTree: true);
                }
                catch (InvalidOperationException)
                {
                }
            });
        }
        finally
        {
            cancellationToken.ThrowIfCancellationRequested();
        }
    }

    private async Task<string> ReadLogsAsync(
        StreamReader reader,
        CancellationToken cancellationToken)
    {
        var lines = new List<string>();
        try
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                var line = await reader
                    .ReadLineAsync(cancellationToken)
                    .ConfigureAwait(false);
                if (line is null)
                    break;
                if (string.IsNullOrWhiteSpace(line))
                    continue;
                lines.Add(line);
                if (lines.Count > 20)
                    lines.RemoveAt(0);
                RunOnUi(() => LastLog = line);
            }
        }
        catch (OperationCanceledException)
        {
        }
        return string.Join(" | ", lines);
    }

    private async Task StopProcessOnlyAsync()
    {
        var process = _process;
        var cancellation = _sessionCancellation;
        var pump = _pumpTask;
        _pumpTask = null;
        _process = null;
        _sessionCancellation = null;
        _activeMode = null;
        IsActive = false;

        cancellation?.Cancel();
        if (process is not null)
        {
            try
            {
                if (!process.HasExited)
                    process.Kill(entireProcessTree: true);
                await process.WaitForExitAsync().ConfigureAwait(false);
            }
            catch (Exception ex) when (
                ex is InvalidOperationException
                    or System.ComponentModel.Win32Exception)
            {
            }
        }
        if (pump is not null)
        {
            try
            {
                await pump.ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
            }
        }
        process?.Dispose();
        cancellation?.Dispose();
    }

    private async Task ClearFinishedSessionAsync(
        Process? process,
        CancellationTokenSource? cancellation)
    {
        if (!ReferenceEquals(process, _process))
            return;
        _process = null;
        _sessionCancellation = null;
        _activeMode = null;
        _pumpTask = null;
        IsActive = false;
        cancellation?.Dispose();
        process?.Dispose();
        await Task.CompletedTask;
    }

    private void ToggleExternalEdge()
    {
        _externalEdge = _externalEdge == CameraTriggerEdge.RisingEdge
            ? CameraTriggerEdge.FallingEdge
            : CameraTriggerEdge.RisingEdge;
        RaisePropertyChanged(nameof(ExternalEdgeText));
    }

    private static void RunOnUi(Action action)
    {
        var dispatcher = Application.Current?.Dispatcher;
        if (dispatcher is null || dispatcher.CheckAccess())
        {
            action();
            return;
        }
        dispatcher.BeginInvoke(action);
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _sessionCancellation?.Cancel();
        if (_process is not null)
        {
            try
            {
                if (!_process.HasExited)
                    _process.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
            }
            _process.Dispose();
        }
        _sessionCancellation?.Dispose();
    }
}
