using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Media;
using GlueInspect.VmViewer.Models;
using GlueInspect.VmViewer.Services;

namespace GlueInspect.VmViewer.ViewModels;

/// <summary>
/// 相机控制：电脑软件触发、电脑连续取景、工控机 Line2 外部触发。
/// 同一时刻只允许一个 SDK 子进程占用相机。
/// </summary>
public sealed class CameraControlViewModel : ObservableObject, IDisposable
{
    private const int MaxLineSamples = 600;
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
    private string _status = "相机未启动；请选择电脑控制或工控机模式";
    private string _lastLog = "等待启动采集进程";
    private string _activeModeText = "空闲";
    private string _frameText = "0 帧";
    private long _receivedFrames;
    private long _lineRiseCount;
    private long _lineTransitionCount;
    private bool? _currentLineHigh;
    private string _currentLineStateText = "等待 LineStatus 采样";
    private Brush _currentLineStateBrush =
        new SolidColorBrush(Color.FromRgb(0x8A, 0x9A, 0xAD));
    private string _lineStatisticsText = "上升沿 0 · 状态变化 0 · 0 点";
    private string _lineLastChangeText = "尚未检测到状态变化";
    private bool _isActive;
    private volatile bool _isLineMonitorActive;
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
            () => !IsActive
                || _activeMode == CameraCaptureMode.LineMonitor);
        StopComputerCommand = new RelayCommand(
            () => _ = StopCurrentAsync("已停止相机采集"),
            () => _activeMode is CameraCaptureMode.Continuous
                or CameraCaptureMode.SoftwareSingle);
        StopIndustrialCommand = new RelayCommand(
            () => _ = StopCurrentAsync("已停止工控机触发接收"),
            () => _activeMode == CameraCaptureMode.ExternalLine2);
        StartLineMonitorCommand = new RelayCommand(
            () => _ = StartLineMonitorAsync(),
            () => !IsLineMonitorActive
                && (_activeMode is null
                    or CameraCaptureMode.ExternalLine2));
        StopLineMonitorCommand = new RelayCommand(
            () => _ = StopLineMonitorAsync(),
            () => IsLineMonitorActive);
    }

    public RelayCommand CaptureSingleCommand { get; }
    public RelayCommand StartContinuousCommand { get; }
    public RelayCommand StartIndustrialCommand { get; }
    public RelayCommand StopComputerCommand { get; }
    public RelayCommand StopIndustrialCommand { get; }
    public RelayCommand StartLineMonitorCommand { get; }
    public RelayCommand StopLineMonitorCommand { get; }
    public ObservableCollection<DigitalLineSample> LineSamples { get; } = [];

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

    public string CurrentLineStateText
    {
        get => _currentLineStateText;
        private set => SetProperty(ref _currentLineStateText, value);
    }

    public Brush CurrentLineStateBrush
    {
        get => _currentLineStateBrush;
        private set => SetProperty(ref _currentLineStateBrush, value);
    }

    public string LineStatisticsText
    {
        get => _lineStatisticsText;
        private set => SetProperty(ref _lineStatisticsText, value);
    }

    public string LineLastChangeText
    {
        get => _lineLastChangeText;
        private set => SetProperty(ref _lineLastChangeText, value);
    }

    public string ExternalActivationText =>
        "工控机触发：Line2 上升沿（RisingEdge）";

    public bool IsSingleFrameCaptureActive =>
        _activeMode == CameraCaptureMode.SoftwareSingle;

    public bool IsContinuousCaptureActive =>
        _activeMode == CameraCaptureMode.Continuous;

    public bool IsComputerModeActive =>
        _activeMode is CameraCaptureMode.SoftwareSingle
            or CameraCaptureMode.Continuous;

    public bool IsIndustrialTriggerActive =>
        _activeMode == CameraCaptureMode.ExternalLine2;

    public string ComputerModeHint => _activeMode == CameraCaptureMode.Continuous
        ? "连续取景中：当前帧只显示原图，不进入检测和结果统计"
        : "点击拍一帧或开始连续拍摄；连续画面只作取景预览";

    public string IndustrialModeHint =>
        "启动后持续接收；Line2 每个上升沿产生一帧，静止电平不重复触发";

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
            StartLineMonitorCommand.Refresh();
            StopLineMonitorCommand.Refresh();
            RaisePropertyChanged(nameof(ComputerModeHint));
        }
    }

    public bool IsLineMonitorActive
    {
        get => _isLineMonitorActive;
        private set
        {
            if (_isLineMonitorActive == value)
                return;
            _isLineMonitorActive = value;
            RaisePropertyChanged();
            StartLineMonitorCommand.Refresh();
            StopLineMonitorCommand.Refresh();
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
        var replacingLineMonitor =
            mode == CameraCaptureMode.ExternalLine2
            && _activeMode == CameraCaptureMode.LineMonitor;
        if ((IsActive && !replacingLineMonitor)
            || mode == CameraCaptureMode.SoftwareSingle)
            return;
        var keepLineMonitor = IsLineMonitorActive;
        await StopProcessOnlyAsync();

        try
        {
            var process = _bridge.Start(
                mode,
                CameraTriggerActivation.RisingEdge,
                monitorLine: mode == CameraCaptureMode.ExternalLine2);
            var cancellation = new CancellationTokenSource();
            _process = process;
            _sessionCancellation = cancellation;
            SetActiveCaptureMode(mode);
            IsLineMonitorActive = keepLineMonitor;
            _receivedFrames = 0;
            IsActive = true;
            ActiveModeText = mode == CameraCaptureMode.Continuous
                ? "电脑控制 · 连续拍摄"
                : keepLineMonitor
                    ? "工控机模式 · 触发接收 + 波形监测"
                    : "工控机模式 · 等待 Line2 触发";
            FrameText = "0 帧";
            Status = mode == CameraCaptureMode.Continuous
                ? "正在启动连续取景"
                : keepLineMonitor
                    ? "正在同时启动外部触发接收和 GPIO1 波形监测"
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

    public async Task StartLineMonitorAsync()
    {
        if (IsLineMonitorActive)
            return;
        if (_activeMode == CameraCaptureMode.ExternalLine2)
        {
            ResetLineMonitorDisplay();
            IsLineMonitorActive = true;
            ActiveModeText = "工控机模式 · 触发接收 + 波形监测";
            Status = "GPIO1 波形监测已打开；工控机触发接收继续运行";
            return;
        }
        if (IsActive)
            return;
        await StopProcessOnlyAsync();

        try
        {
            var process = _bridge.Start(
                CameraCaptureMode.LineMonitor,
                CameraTriggerActivation.RisingEdge);
            var cancellation = new CancellationTokenSource();
            _process = process;
            _sessionCancellation = cancellation;
            SetActiveCaptureMode(CameraCaptureMode.LineMonitor);
            ResetLineMonitorDisplay();
            IsLineMonitorActive = true;
            IsActive = true;
            ActiveModeText = "信号监测 · GPIO1/Line2";
            Status = "正在打开 GPIO1/Line2 数字状态监测";
            LastLog = "数字状态监测进程已启动";
            _pumpTask = RunLineMonitorSessionAsync(
                process,
                cancellation);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            IsLineMonitorActive = false;
            IsActive = false;
            ActiveModeText = "空闲";
            Status = $"GPIO1/Line2 数字监测启动失败：{ex.Message}";
            LastLog = ex.Message;
        }
    }

    public async Task StopCurrentAsync(string finalStatus)
    {
        IsLineMonitorActive = false;
        await StopProcessOnlyAsync();
        ActiveModeText = "空闲";
        Status = finalStatus;
    }

    public async Task StopLineMonitorAsync()
    {
        if (!IsLineMonitorActive)
            return;
        if (_activeMode == CameraCaptureMode.LineMonitor)
        {
            await StopCurrentAsync("已停止 GPIO1/Line2 数字监测");
            return;
        }

        IsLineMonitorActive = false;
        if (_activeMode == CameraCaptureMode.ExternalLine2)
        {
            ActiveModeText = "工控机模式 · 等待 Line2 触发";
            Status = "GPIO1 波形监测已关闭；工控机触发接收继续运行";
        }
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
                CameraTriggerActivation.RisingEdge);
            cancellation = new CancellationTokenSource();
            _process = process;
            _sessionCancellation = cancellation;
            SetActiveCaptureMode(CameraCaptureMode.SoftwareSingle);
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

    private async Task RunLineMonitorSessionAsync(
        Process process,
        CancellationTokenSource cancellation)
    {
        var cancellationToken = cancellation.Token;
        try
        {
            var stderrTask = ReadLogsAsync(
                process.StandardError,
                cancellationToken);
            await process.WaitForExitAsync(
                cancellationToken).ConfigureAwait(false);
            var logs = await stderrTask.ConfigureAwait(false);
            if (!cancellationToken.IsCancellationRequested)
            {
                var exitCode = process.ExitCode;
                RunOnUi(() =>
                {
                    Status = exitCode == 0
                        ? "GPIO1/Line2 数字监测已经结束"
                        : $"GPIO1/Line2 数字监测异常退出，"
                          + $"退出码 {exitCode}：{logs}";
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
                Status = $"GPIO1/Line2 数字监测失败：{ex.Message}";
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

    private void ResetLineMonitorDisplay()
    {
        LineSamples.Clear();
        _currentLineHigh = null;
        _lineRiseCount = 0;
        _lineTransitionCount = 0;
        CurrentLineStateText = "等待 LineStatus 采样";
        CurrentLineStateBrush =
            new SolidColorBrush(Color.FromRgb(0x8A, 0x9A, 0xAD));
        LineStatisticsText = "上升沿 0 · 状态变化 0 · 0 点";
        LineLastChangeText = "尚未检测到状态变化";
    }

    private void AppendLineSample(DigitalLineSample sample)
    {
        RunOnUi(() =>
        {
            var previous = _currentLineHigh;
            _currentLineHigh = sample.IsHigh;
            LineSamples.Add(sample);
            while (LineSamples.Count > MaxLineSamples)
                LineSamples.RemoveAt(0);

            CurrentLineStateText = sample.IsHigh
                ? "HIGH · 相机识别为高电平"
                : "LOW · 相机识别为低电平";
            CurrentLineStateBrush = sample.IsHigh
                ? new SolidColorBrush(Color.FromRgb(0x75, 0xDD, 0xF7))
                : new SolidColorBrush(Color.FromRgb(0xA8, 0xB3, 0xC1));
            if (previous is not null && previous != sample.IsHigh)
            {
                _lineTransitionCount++;
                if (!previous.Value && sample.IsHigh)
                    _lineRiseCount++;
                LineLastChangeText =
                    "最后变化 "
                    + DateTimeOffset
                        .FromUnixTimeMilliseconds(sample.TimestampUnixMs)
                        .ToLocalTime()
                        .ToString("HH:mm:ss.fff", CultureInfo.InvariantCulture);
            }
            LineStatisticsText =
                $"上升沿 {_lineRiseCount} · 状态变化 {_lineTransitionCount}"
                + $" · {LineSamples.Count} 点";
        });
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
                if (DigitalLineMonitorProtocol.TryParse(
                        line,
                        out var lineSample)
                    && lineSample is not null)
                {
                    if (_isLineMonitorActive)
                        AppendLineSample(lineSample);
                    continue;
                }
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
        SetActiveCaptureMode(null);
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
        SetActiveCaptureMode(null);
        _pumpTask = null;
        IsLineMonitorActive = false;
        IsActive = false;
        cancellation?.Dispose();
        process?.Dispose();
        await Task.CompletedTask;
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

    private void SetActiveCaptureMode(CameraCaptureMode? mode)
    {
        if (_activeMode == mode)
            return;
        _activeMode = mode;
        RaisePropertyChanged(nameof(IsSingleFrameCaptureActive));
        RaisePropertyChanged(nameof(IsContinuousCaptureActive));
        RaisePropertyChanged(nameof(IsComputerModeActive));
        RaisePropertyChanged(nameof(IsIndustrialTriggerActive));
        RaisePropertyChanged(nameof(ComputerModeHint));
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
