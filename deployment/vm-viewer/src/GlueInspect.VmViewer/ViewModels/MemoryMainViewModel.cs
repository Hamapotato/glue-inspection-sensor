using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Channels;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using GlueInspect.VmViewer.Models;
using GlueInspect.VmViewer.Services;

namespace GlueInspect.VmViewer.ViewModels;

/// <summary>
/// 本地图像检测工作台。
/// BF2 图片文件夹、掩膜后端和相机帧都在进程内编排，默认不启动 TCP 监听。
/// </summary>
public sealed class MemoryMainViewModel : ObservableObject, IDisposable
{
    private readonly ViewerOptions _options;
    private readonly HistoryStore _historyStore;
    private readonly BackendSettingsStore _backendSettingsStore;
    private readonly IInspectionBackend _inspectionBackend;
    private readonly Channel<CapturedCameraFrame> _cameraInspectionQueue;
    private readonly CancellationTokenSource _lifetimeCancellation = new();
    private readonly Task _cameraInspectionConsumer;
    private readonly SemaphoreSlim _operationGate = new(1, 1);
    private readonly InspectionStatistics _statistics = new();
    private BitmapSource? _originalImage;
    private BitmapSource? _caliperImage;
    private BitmapSource? _routeMapImage;
    private BitmapSource? _lastLiveOriginalImage;
    private BitmapSource? _lastLiveCaliperImage;
    private BitmapSource? _lastLiveRouteMapImage;
    private string _originalName = "等待本地样本原图";
    private string _caliperName = "等待检测叠加图";
    private string _routeMapName = "等待胶条识别掩膜";
    private string _lastLiveOriginalName = "等待本地样本原图";
    private string _lastLiveCaliperName = "等待检测叠加图";
    private string _lastLiveRouteMapName = "等待胶条识别掩膜";
    private string _verdictText = "待判定";
    private string _verdictSubText = "等待选择本地样本";
    private string _defectSummaryText = "等待缺陷明细";
    private Brush _verdictBrush = new SolidColorBrush(Color.FromRgb(0x6B, 0x77, 0x87));
    private string _inputModeState = "本地输入模式";
    private Brush _inputModeBrush =
        new SolidColorBrush(Color.FromRgb(0x2E, 0xC4, 0x8C));
    private string _lastUpdate = "—";
    private int _frameCount;
    private string _historyCount = "0";
    private string _status = "等待选择图像文件夹";
    private string _lastLiveVerdict = "待判定";
    private string _lastLiveVerdictSubText = "等待选择本地样本";
    private string _lastLiveDefectSummaryText = "等待缺陷明细";
    private Brush _lastLiveVerdictBrush =
        new SolidColorBrush(Color.FromRgb(0x6B, 0x77, 0x87));
    private bool _historyMode;
    private HistoryRecord? _selectedHistory;
    private bool _clearInProgress;
    private bool _disposed;
    private long _cameraFramesQueued;
    private long _cameraFramesDropped;
    private long _cameraFrameSequence;

    public MemoryMainViewModel(ViewerOptions options)
    {
        _options = options;
        _historyStore = new HistoryStore(options.HistoryFolder);
        _backendSettingsStore = new BackendSettingsStore();
        _inspectionBackend = new PythonRouteInspectionBackend(
            options,
            _backendSettingsStore);
        Controller = new InputControllerViewModel(
            options,
            _inspectionBackend,
            SubmitFrameAsync,
            clearApprovedWorkpiece: ClearApprovedWorkpieceAsync,
            industrialPcSignal: new ReservedIndustrialPcSignalSender());
        BackendSettings = new BackendSettingsViewModel(
            _backendSettingsStore,
            new PythonBackendSettingsCatalog(options).LoadAsync,
            options.WorkspaceRoot,
            folder => Controller.LoadFolderAsync(folder),
            template => string.IsNullOrWhiteSpace(template)
                ? Controller.ClearTemplateAsync()
                : Controller.LoadTemplateAsync(template));
        Controller.FolderLoaded += BackendSettings.TrackActiveInputFolder;
        _cameraInspectionQueue = Channel.CreateBounded<CapturedCameraFrame>(
            new BoundedChannelOptions(2)
            {
                SingleReader = true,
                SingleWriter = true,
                FullMode = BoundedChannelFullMode.DropWrite,
            },
            itemDropped: _ => Interlocked.Increment(
                ref _cameraFramesDropped));
        _cameraInspectionConsumer = ConsumeCameraInspectionQueueAsync();
        CameraControl = new CameraControlViewModel(
            options,
            SubmitCameraPreviewAsync,
            QueueIndustrialCameraFrameAsync);
        OpenHistoryFolderCommand = new RelayCommand(OpenHistoryFolder);
        RefreshHistoryCommand = new RelayCommand(RefreshHistory);
        ClearHistoryCommand = new RelayCommand(
            () => _ = ClearHistoryAsync(),
            () => !_clearInProgress);
        ReturnLiveCommand = new RelayCommand(ReturnToLive);
        FitCommand = new RelayCommand(() => FitRequested?.Invoke());
    }

    public ObservableCollection<HistoryRecord> HistoryRecords { get; } = [];
    public ObservableCollection<ResultMarker> ResultMarkers { get; } = [];
    public ObservableCollection<DefectTypeCount> DefectStatistics { get; } = [];
    public InputControllerViewModel Controller { get; }
    public CameraControlViewModel CameraControl { get; }
    public BackendSettingsViewModel BackendSettings { get; }

    public RelayCommand OpenHistoryFolderCommand { get; }
    public RelayCommand RefreshHistoryCommand { get; }
    public RelayCommand ClearHistoryCommand { get; }
    public RelayCommand ReturnLiveCommand { get; }
    public RelayCommand FitCommand { get; }
    public event Action? FitRequested;

    public BitmapSource? OriginalImage
    {
        get => _originalImage;
        private set => SetProperty(ref _originalImage, value);
    }

    public BitmapSource? CaliperImage
    {
        get => _caliperImage;
        private set => SetProperty(ref _caliperImage, value);
    }

    public BitmapSource? RouteMapImage
    {
        get => _routeMapImage;
        private set
        {
            if (!SetProperty(ref _routeMapImage, value))
                return;
            RaisePropertyChanged(nameof(HasRouteMap));
        }
    }

    public bool HasRouteMap => RouteMapImage is not null;

    public string OriginalName
    {
        get => _originalName;
        private set => SetProperty(ref _originalName, value);
    }

    public string CaliperName
    {
        get => _caliperName;
        private set => SetProperty(ref _caliperName, value);
    }

    public string RouteMapName
    {
        get => _routeMapName;
        private set => SetProperty(ref _routeMapName, value);
    }

    public string VerdictText
    {
        get => _verdictText;
        private set => SetProperty(ref _verdictText, value);
    }

    public string VerdictSubText
    {
        get => _verdictSubText;
        private set => SetProperty(ref _verdictSubText, value);
    }

    public string DefectSummaryText
    {
        get => _defectSummaryText;
        private set => SetProperty(ref _defectSummaryText, value);
    }

    public string LiveDefectSummaryText => _lastLiveDefectSummaryText;

    public Brush VerdictBrush
    {
        get => _verdictBrush;
        private set => SetProperty(ref _verdictBrush, value);
    }

    public string InputModeState
    {
        get => _inputModeState;
        private set => SetProperty(ref _inputModeState, value);
    }

    public Brush InputModeBrush
    {
        get => _inputModeBrush;
        private set => SetProperty(ref _inputModeBrush, value);
    }

    public string LastUpdate
    {
        get => _lastUpdate;
        private set => SetProperty(ref _lastUpdate, value);
    }

    public int FrameCount
    {
        get => _frameCount;
        private set => SetProperty(ref _frameCount, value);
    }

    public string HistoryCount
    {
        get => _historyCount;
        private set => SetProperty(ref _historyCount, value);
    }

    public string ResultWallCountText =>
        $"累计 {_statistics.TotalFrames} 次";

    public bool HasResults => ResultMarkers.Count > 0;

    public bool HasDefects => DefectStatistics.Count > 0;

    public string SuccessRateText => _statistics.TotalFrames == 0
        ? "—"
        : (_statistics.SuccessRate * 100).ToString(
            "0.0",
            CultureInfo.InvariantCulture) + "%";

    public long TotalFrames => _statistics.TotalFrames;

    public long OkCount => _statistics.OkFrames;

    public long NgCount => _statistics.NgFrames;

    public long UnknownCount => _statistics.UnknownFrames;

    public long TotalFlawCount => _statistics.TotalFlaws;

    public string Status
    {
        get => _status;
        private set => SetProperty(ref _status, value);
    }

    public string HistoryFolder => _historyStore.RootDirectory;

    public HistoryRecord? SelectedHistory
    {
        get => _selectedHistory;
        set
        {
            if (!SetProperty(ref _selectedHistory, value) || value is null)
                return;
            ShowHistory(value);
        }
    }

    public bool IsHistoryMode => _historyMode;

    public string InputModeDetail =>
        "TCP 监听未启用 · BF2 文件夹 / 相机控制 / 掩膜识别";

    public async Task StartAsync()
    {
        RefreshHistory();
        Status = "本地输入模式已就绪；TCP 监听未启用";
        await BackendSettings.InitializeAsync();
        await Controller.RestoreLastSelectionsAsync();
    }

    /// <summary>接收控制端生成的内存帧，与 VM TCP 帧共用同一展示和历史链路。</summary>
    public Task SubmitFrameAsync(MemoryFrame frame) =>
        ProcessFrameOnUiThreadAsync(frame);

    /// <summary>
    /// 电脑控制拍摄只更新原图预览，不送入检测、不累计结果墙和成功率。
    /// </summary>
    public Task SubmitCameraPreviewAsync(
        MemoryImage image,
        long timestampUnixMs,
        string sourceLabel) =>
        RunOnUiThreadAsync(
            () => ApplyCameraPreviewAsync(
                image,
                timestampUnixMs,
                sourceLabel));

    /// <summary>
    /// 工控机外部触发帧进入内存队列；采集线程不等待检测完成。
    /// </summary>
    public Task QueueIndustrialCameraFrameAsync(
        CapturedCameraFrame frame)
    {
        Interlocked.Increment(ref _cameraFramesQueued);
        if (!_cameraInspectionQueue.Writer.TryWrite(frame))
            Interlocked.Increment(ref _cameraFramesDropped);
        return Task.CompletedTask;
    }

    private async Task ConsumeCameraInspectionQueueAsync()
    {
        try
        {
            await foreach (var frame in _cameraInspectionQueue.Reader
                               .ReadAllAsync(_lifetimeCancellation.Token))
            {
                try
                {
                    var result = await _inspectionBackend.InspectAsync(
                        new InspectionBackendRequest(
                            frame.FrameName,
                            ImagePath: null,
                            CameraImage: frame.Image),
                        _options.ControllerOutputFolder,
                        _lifetimeCancellation.Token);
                    var overlay = MemoryImageFileLoader.Load(
                        result.OverlayPath);
                    var auxiliaryPath =
                        result.AuxiliaryImagePath ?? result.RouteMapPath;
                    var routeMap = string.IsNullOrWhiteSpace(auxiliaryPath)
                        ? null
                        : MemoryImageFileLoader.Load(auxiliaryPath);
                    await ProcessFrameOnUiThreadAsync(
                        new MemoryFrame(
                            unchecked((ulong)Interlocked.Increment(
                                ref _cameraFrameSequence)),
                            frame.TimestampUnixMs,
                            VerdictCode(result.Verdict),
                            result.FlawCount,
                            result.DefectTypes,
                            frame.Image,
                            overlay,
                            routeMap,
                            frame.FrameName));
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    await ApplyCameraUnknownAsync(
                        frame,
                        ex.Message);
                }
            }
        }
        catch (OperationCanceledException)
        {
        }
    }

    private Task ApplyCameraPreviewAsync(
        MemoryImage image,
        long timestampUnixMs,
        string sourceLabel)
    {
        var dispatcher = Application.Current.Dispatcher;
        if (dispatcher.CheckAccess())
            return ProcessPreviewAsync();
        return dispatcher
            .InvokeAsync(new Func<Task>(ProcessPreviewAsync))
            .Task
            .Unwrap();

        async Task ProcessPreviewAsync()
        {
            await _operationGate.WaitAsync();
            try
            {
                var original = MemoryImageConverter.ToBitmapSource(image);
                var localTime = DateTimeOffset
                    .FromUnixTimeMilliseconds(timestampUnixMs)
                    .ToLocalTime();
                _lastLiveOriginalImage = original;
                _lastLiveCaliperImage = null;
                _lastLiveRouteMapImage = null;
                _lastLiveOriginalName =
                    $"{sourceLabel} · {image.Width}×{image.Height} "
                    + image.PixelFormatText;
                _lastLiveCaliperName = "电脑控制预览不执行检测";
                _lastLiveRouteMapName =
                    "电脑控制预览不执行识别，没有胶条掩膜";
                _lastLiveVerdict = "UNKNOWN";
                _lastLiveVerdictSubText =
                    $"电脑控制实时预览 · {localTime:HH:mm:ss.fff}";
                _lastLiveDefectSummaryText = "当前帧未送入检测程序";
                _lastLiveVerdictBrush = VerdictBrushFor("UNKNOWN");
                if (!_historyMode)
                {
                    OriginalImage = original;
                    CaliperImage = null;
                    RouteMapImage = null;
                    OriginalName = _lastLiveOriginalName;
                    CaliperName = _lastLiveCaliperName;
                    RouteMapName = _lastLiveRouteMapName;
                    SetDisplayedVerdict(
                        _lastLiveVerdict,
                        _lastLiveVerdictSubText,
                        _lastLiveDefectSummaryText,
                        _lastLiveVerdictBrush);
                }
                RaisePropertyChanged(nameof(LiveDefectSummaryText));
                LastUpdate = localTime.ToString(
                    "yyyy-MM-dd HH:mm:ss",
                    CultureInfo.CurrentCulture);
                Status =
                    $"{sourceLabel} · {image.Width}×{image.Height} "
                    + image.PixelFormatText
                    + " · 仅显示，不检测、不计入结果墙";
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Status = $"相机预览解码失败：{ex.Message}";
            }
            finally
            {
                _operationGate.Release();
            }
        }
    }

    private Task ApplyCameraUnknownAsync(
        CapturedCameraFrame frame,
        string reason)
    {
        var dispatcher = Application.Current.Dispatcher;
        if (dispatcher.CheckAccess())
            return ApplyOnUiAsync();
        return dispatcher
            .InvokeAsync(new Func<Task>(ApplyOnUiAsync))
            .Task
            .Unwrap();

        async Task ApplyOnUiAsync()
        {
            await _operationGate.WaitAsync();
            try
            {
                var original = MemoryImageConverter.ToBitmapSource(
                    frame.Image);
                var localTime = DateTimeOffset
                    .FromUnixTimeMilliseconds(frame.TimestampUnixMs)
                    .ToLocalTime();
                var detail =
                    $"工控机触发帧 {frame.FrameName} 已从内存送入检测入口；"
                    + $"当前后端不可用：{reason}";
                _lastLiveOriginalImage = original;
                _lastLiveCaliperImage = null;
                _lastLiveRouteMapImage = null;
                _lastLiveOriginalName =
                    $"工控机触发 · {frame.Image.Width}×{frame.Image.Height} "
                    + frame.Image.PixelFormatText;
                _lastLiveCaliperName = "真实相机检测叠加图尚未接入";
                _lastLiveRouteMapName = "当前相机帧没有胶条识别掩膜";
                _lastLiveVerdict = "UNKNOWN";
                _lastLiveVerdictSubText =
                    $"内存帧 · {localTime:HH:mm:ss.fff} · BF2 掩膜识别失败";
                _lastLiveDefectSummaryText = detail;
                _lastLiveVerdictBrush = VerdictBrushFor("UNKNOWN");
                FrameCount++;
                RecordDashboardResult("UNKNOWN", [], 0);
                if (!_historyMode)
                {
                    OriginalImage = original;
                    CaliperImage = null;
                    RouteMapImage = null;
                    OriginalName = _lastLiveOriginalName;
                    CaliperName = _lastLiveCaliperName;
                    RouteMapName = _lastLiveRouteMapName;
                    SetDisplayedVerdict(
                        _lastLiveVerdict,
                        _lastLiveVerdictSubText,
                        _lastLiveDefectSummaryText,
                        _lastLiveVerdictBrush);
                }
                RaisePropertyChanged(nameof(LiveDefectSummaryText));
                LastUpdate = localTime.ToString(
                    "yyyy-MM-dd HH:mm:ss",
                    CultureInfo.CurrentCulture);
                Status =
                    $"工控机帧已入队并调用检测入口 · 队列累计 "
                    + $"{Interlocked.Read(ref _cameraFramesQueued)} · 丢弃 "
                    + $"{Interlocked.Read(ref _cameraFramesDropped)} · {detail}";
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Status = $"工控机相机帧处理失败：{ex.Message}";
            }
            finally
            {
                _operationGate.Release();
            }
        }
    }

    private static Task RunOnUiThreadAsync(Func<Task> action)
    {
        var dispatcher = Application.Current?.Dispatcher;
        if (dispatcher is null || dispatcher.CheckAccess())
            return action();
        return dispatcher
            .InvokeAsync(action)
            .Task
            .Unwrap();
    }

    private static byte VerdictCode(string verdict) =>
        verdict.ToUpperInvariant() switch
        {
            "OK" => 0,
            "NG" => 1,
            _ => 2,
        };

    /// <summary>仅用于界面截图预览，不创建检测历史。</summary>
    public void ApplyResult(string verdict)
    {
        var normalized = verdict.Trim().ToUpperInvariant();
        _lastLiveVerdict = normalized is "OK" or "NG" ? normalized : "UNKNOWN";
        _lastLiveVerdictSubText = "界面预览，不是 VM 实时帧";
        _lastLiveDefectSummaryText = "界面预览，未提供缺陷明细";
        _lastLiveVerdictBrush = VerdictBrushFor(_lastLiveVerdict);
        SetDisplayedVerdict(
            _lastLiveVerdict,
            _lastLiveVerdictSubText,
            _lastLiveDefectSummaryText,
            _lastLiveVerdictBrush);
        RecordDashboardResult(_lastLiveVerdict, [], 0);
        RaisePropertyChanged(nameof(LiveDefectSummaryText));
    }

    private Task ProcessFrameOnUiThreadAsync(MemoryFrame frame)
    {
        var dispatcher = Application.Current.Dispatcher;
        if (dispatcher.CheckAccess())
            return ApplyFrameAsync(frame);
        return dispatcher
            .InvokeAsync(new Func<Task>(() => ApplyFrameAsync(frame)))
            .Task
            .Unwrap();
    }

    private async Task ApplyFrameAsync(MemoryFrame frame)
    {
        await _operationGate.WaitAsync();
        try
        {
            var original = MemoryImageConverter.ToBitmapSource(frame.Original);
            var caliper = MemoryImageConverter.ToBitmapSource(frame.Caliper);
            var routeMap = frame.RouteMap is null
                ? null
                : MemoryImageConverter.ToBitmapSource(frame.RouteMap);
            var localTime = frame.TimestampUtc.ToLocalTime();
            var brush = VerdictBrushFor(frame.Verdict);
            var subText =
                $"内存帧 {frame.FrameId} · {localTime:HH:mm:ss.fff} · "
                + $"缺陷 {frame.FlawCount}";

            _lastLiveOriginalImage = original;
            _lastLiveCaliperImage = caliper;
            _lastLiveRouteMapImage = routeMap;
            var sourceLabel = string.IsNullOrWhiteSpace(frame.SourceLabel)
                ? "内存"
                : frame.SourceLabel;
            _lastLiveOriginalName = $"{sourceLabel} · 原图 "
                + $"{frame.Original.Width}×{frame.Original.Height} "
                + frame.Original.PixelFormatText;
            _lastLiveCaliperName = $"{sourceLabel} · 检测叠加图 "
                + $"{frame.Caliper.Width}×{frame.Caliper.Height} "
                + frame.Caliper.PixelFormatText;
            _lastLiveRouteMapName = routeMap is null
                ? "当前输入帧没有胶条识别掩膜"
                : $"{sourceLabel} · 胶条识别掩膜";
            _lastLiveVerdict = frame.Verdict;
            _lastLiveVerdictSubText = subText;
            _lastLiveDefectSummaryText = frame.DefectSummaryText;
            _lastLiveVerdictBrush = brush;

            FrameCount++;
            RecordDashboardResult(
                frame.Verdict,
                frame.DefectTypes,
                frame.FlawCount);
            RaisePropertyChanged(nameof(LiveDefectSummaryText));
            LastUpdate = localTime.ToString(
                "yyyy-MM-dd HH:mm:ss",
                CultureInfo.CurrentCulture);
            if (!_historyMode)
            {
                OriginalImage = original;
                CaliperImage = caliper;
                RouteMapImage = routeMap;
                OriginalName = _lastLiveOriginalName;
                CaliperName = _lastLiveCaliperName;
                RouteMapName = _lastLiveRouteMapName;
                SetDisplayedVerdict(
                    frame.Verdict,
                    subText,
                    frame.DefectSummaryText,
                    brush);
            }

            if (frame.VerdictCode == 0)
            {
                Status = $"收到 {frame.Verdict} 内存帧，未写硬盘 · {frame.FrameSummary}";
                return;
            }
            if (frame.VerdictCode == 2)
            {
                Status = $"收到未知判定内存帧，未写硬盘 · {frame.FrameSummary}";
                return;
            }

            try
            {
                Status = $"收到 NG 内存帧，正在保存缺陷图片 · {frame.FrameSummary}";
                var record = await _historyStore.SaveNgMemoryFrameAsync(frame);
                HistoryRecords.Insert(0, record);
                HistoryCount = HistoryRecords.Count.ToString(CultureInfo.CurrentCulture);
                Status =
                    $"NG 已保存 · 帧 {frame.FrameId} · {record.SequenceText}";
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Status = $"NG 已显示，但缺陷图片保存失败：{ex.Message}";
            }
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"内存帧解码失败：{ex.Message}";
        }
        finally
        {
            _operationGate.Release();
        }
    }

    private async Task ClearHistoryAsync()
    {
        if (_clearInProgress)
            return;

        try
        {
            var confirmation = MessageBox.Show(
                "将永久删除以下目录中的全部 NG 历史记录和缺陷图片，"
                + "并清空当前 OK/NG 矩阵、成功率和缺陷统计：\n\n"
                + $"{_historyStore.RootDirectory}\n\n"
                + "当前原图画面不会被清空。此操作无法撤销，是否继续？",
                "清除矩阵与 NG 历史",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning,
                MessageBoxResult.No);
            if (confirmation != MessageBoxResult.Yes)
                return;

            await ClearRoundAndHistoryCoreAsync();
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"清除矩阵与历史失败：{ex.Message}";
        }
    }

    /// <summary>人工确认通过后无需二次确认，清除本轮矩阵和本地 NG 历史。</summary>
    public Task ClearApprovedWorkpieceAsync() =>
        ClearRoundAndHistoryCoreAsync();

    private async Task<CleanupResult> ClearRoundAndHistoryCoreAsync()
    {
        if (_clearInProgress)
            throw new InvalidOperationException("已有清理操作正在执行");

        _clearInProgress = true;
        ClearHistoryCommand.Refresh();
        try
        {
            await _operationGate.WaitAsync();
            try
            {
                Status = "正在清除 OK/NG 矩阵和本地 NG 历史…";
                CleanupResult? cleanup = null;
                Exception? historyFailure = null;
                try
                {
                    cleanup = await _historyStore.ClearAllAsync();
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    historyFailure = ex;
                }

                HistoryRecords.Clear();
                HistoryCount = "0";
                _historyMode = false;
                _selectedHistory = null;
                RaisePropertyChanged(nameof(IsHistoryMode));
                RaisePropertyChanged(nameof(SelectedHistory));
                ReturnToLive();
                ClearResultWallAndStatistics();

                if (historyFailure is not null)
                {
                    throw new IOException(
                        $"矩阵已清除，但 NG 历史删除失败：{historyFailure.Message}",
                        historyFailure);
                }
                if (cleanup is null)
                    throw new InvalidOperationException("历史清理未返回结果");

                Status = cleanup.HasFailures
                    ? $"矩阵与统计已清除；NG 历史中有 "
                        + $"{cleanup.FailedPaths.Count} 个文件无法删除"
                    : $"已清除 OK/NG 矩阵、统计和 "
                        + $"{cleanup.DeletedCount} 个 NG 历史项目";
                return cleanup;
            }
            finally
            {
                _operationGate.Release();
            }
        }
        finally
        {
            _clearInProgress = false;
            ClearHistoryCommand.Refresh();
        }
    }

    private void ClearResultWallAndStatistics()
    {
        ResultMarkers.Clear();
        DefectStatistics.Clear();
        _statistics.Reset();
        FrameCount = 0;
        LastUpdate = "—";
        RaisePropertyChanged(nameof(ResultWallCountText));
        RaisePropertyChanged(nameof(HasResults));
        RaisePropertyChanged(nameof(HasDefects));
        RaisePropertyChanged(nameof(SuccessRateText));
        RaisePropertyChanged(nameof(TotalFrames));
        RaisePropertyChanged(nameof(OkCount));
        RaisePropertyChanged(nameof(NgCount));
        RaisePropertyChanged(nameof(UnknownCount));
        RaisePropertyChanged(nameof(TotalFlawCount));
    }

    private void ShowHistory(HistoryRecord record)
    {
        _historyMode = true;
        RaisePropertyChanged(nameof(IsHistoryMode));
        OriginalImage = TryLoadImage(record.OriginalPath);
        CaliperImage = TryLoadImage(record.CaliperPath);
        RouteMapImage = TryLoadImage(record.RouteMapPath);
        OriginalName = record.OriginalSourceName ?? "该记录缺少原图";
        CaliperName = record.CaliperSourceName ?? "该记录缺少卡尺图";
        RouteMapName = record.RouteMapPath is null
            ? "该历史记录没有胶条识别掩膜"
            : "胶条识别掩膜";
        SetDisplayedVerdict(
            record.Verdict,
            $"NG 历史记录 · {record.TimeText}",
            record.DefectSummaryText,
            VerdictBrushFor(record.Verdict));
        Status =
            $"正在查看 NG 历史记录 {record.SequenceText}"
            + (string.IsNullOrWhiteSpace(record.FrameDetail)
                ? ""
                : $" · {record.FrameDetail}");
    }

    private void ReturnToLive()
    {
        _historyMode = false;
        _selectedHistory = null;
        RaisePropertyChanged(nameof(SelectedHistory));
        RaisePropertyChanged(nameof(IsHistoryMode));
        OriginalImage = _lastLiveOriginalImage;
        CaliperImage = _lastLiveCaliperImage;
        RouteMapImage = _lastLiveRouteMapImage;
        OriginalName = _lastLiveOriginalName;
        CaliperName = _lastLiveCaliperName;
        RouteMapName = _lastLiveRouteMapName;
        SetDisplayedVerdict(
            _lastLiveVerdict,
            _lastLiveVerdictSubText,
            _lastLiveDefectSummaryText,
            _lastLiveVerdictBrush);
    }

    private void RefreshHistory()
    {
        try
        {
            var records = _historyStore.LoadAll();
            HistoryRecords.Clear();
            foreach (var record in records)
                HistoryRecords.Add(record);
            HistoryCount = HistoryRecords.Count.ToString(CultureInfo.CurrentCulture);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"读取历史记录失败：{ex.Message}";
        }
    }

    private void SetDisplayedVerdict(
        string text,
        string subText,
        string defectSummaryText,
        Brush brush)
    {
        VerdictText = text;
        VerdictSubText = subText;
        DefectSummaryText = defectSummaryText;
        VerdictBrush = brush;
    }

    private void RecordDashboardResult(
        string verdict,
        IReadOnlyList<int> defectTypes,
        int flawCount)
    {
        _statistics.Record(verdict, defectTypes, flawCount);
        ResultMarkers.Add(new ResultMarker(verdict));

        DefectStatistics.Clear();
        foreach (var statistic in _statistics.DefectCounts)
            DefectStatistics.Add(statistic);

        RaisePropertyChanged(nameof(ResultWallCountText));
        RaisePropertyChanged(nameof(HasResults));
        RaisePropertyChanged(nameof(HasDefects));
        RaisePropertyChanged(nameof(SuccessRateText));
        RaisePropertyChanged(nameof(TotalFrames));
        RaisePropertyChanged(nameof(OkCount));
        RaisePropertyChanged(nameof(NgCount));
        RaisePropertyChanged(nameof(UnknownCount));
        RaisePropertyChanged(nameof(TotalFlawCount));
    }

    private static SolidColorBrush VerdictBrushFor(string verdict) =>
        new(verdict switch
        {
            "OK" => Color.FromRgb(0x2E, 0xC4, 0x8C),
            "NG" => Color.FromRgb(0xEF, 0x44, 0x59),
            _ => Color.FromRgb(0xF4, 0xB7, 0x42),
        });

    private static BitmapImage? TryLoadImage(string? path)
    {
        if (path is null || !File.Exists(path))
            return null;
        try
        {
            using var file = new FileStream(
                path,
                FileMode.Open,
                FileAccess.Read,
                FileShare.ReadWrite | FileShare.Delete);
            using var stream = new MemoryStream();
            file.CopyTo(stream);
            stream.Position = 0;
            var image = new BitmapImage();
            image.BeginInit();
            image.CacheOption = BitmapCacheOption.OnLoad;
            image.StreamSource = stream;
            image.EndInit();
            image.Freeze();
            return image;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            return null;
        }
    }

    private void OpenHistoryFolder()
    {
        if (!Directory.Exists(HistoryFolder))
            Directory.CreateDirectory(HistoryFolder);
        Process.Start(new ProcessStartInfo("explorer.exe", HistoryFolder)
        {
            UseShellExecute = true,
        });
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        CameraControl.Dispose();
        _lifetimeCancellation.Cancel();
        _cameraInspectionQueue.Writer.TryComplete();
        Controller.Dispose();
        _lifetimeCancellation.Dispose();
        _operationGate.Dispose();
    }
}
