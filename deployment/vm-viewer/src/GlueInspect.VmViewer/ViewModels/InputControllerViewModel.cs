using System.Collections.ObjectModel;
using System.IO;
using System.Windows;
using GlueInspect.VmViewer.Models;
using GlueInspect.VmViewer.Services;
using Microsoft.Win32;

namespace GlueInspect.VmViewer.ViewModels;

/// <summary>
/// 输入控制端：扫描文件夹、选择单张、连续送入自研后端并刷新前端结果。
/// 相机只通过 ICameraImageSource 接口接入，当前不伪造已连接状态。
/// </summary>
public sealed class InputControllerViewModel : ObservableObject, IDisposable
{
    private readonly ViewerOptions _options;
    private readonly IInspectionBackend _backend;
    private readonly Func<MemoryFrame, Task> _submitFrame;
    private readonly ICameraImageSource _cameraSource;
    private readonly SemaphoreSlim _inspectionGate = new(1, 1);
    private CancellationTokenSource? _continuousCts;
    private CancellationTokenSource? _singleInspectionCts;
    private SampleImageItem? _selectedImage;
    private string _folderPath = "尚未选择图像文件夹";
    private string _folderSummary = "打开包含 PNG/JPG 等图像的目录";
    private string _templatePath = "尚未选择总体模板";
    private string _templateName = "未选择模板";
    private string _templateStatus = "可先选择模板图片，再选择样本文件夹";
    private string? _templateSelectionPath;
    private string _status = "等待选择输入文件夹";
    private string _selectedResult = "选择一张图片开始检测";
    private string _progressText = "0 / 0";
    private int _intervalMs = 800;
    private bool _isBusy;
    private bool _isContinuous;
    private bool _suppressSelection;
    private bool _isInputPanelVisible = true;
    private bool _isSystemPanelVisible;
    private bool _disposed;
    private long _localFrameSequence;

    public InputControllerViewModel(
        ViewerOptions options,
        IInspectionBackend backend,
        Func<MemoryFrame, Task> submitFrame,
        ICameraImageSource? cameraSource = null)
    {
        _options = options;
        _backend = backend;
        _submitFrame = submitFrame;
        _cameraSource = cameraSource ?? new NotConfiguredCameraImageSource();

        SelectTemplateCommand = new RelayCommand(
            SelectTemplate,
            () => !IsBusy && !IsContinuous);
        OpenFolderCommand = new RelayCommand(
            OpenFolder,
            () => !IsBusy && !IsContinuous);
        InspectCurrentCommand = new RelayCommand(
            () => _ = InspectSelectedManuallyAsync(),
            () => SelectedImage is not null && !IsBusy && !IsContinuous);
        StartContinuousCommand = new RelayCommand(
            () => _ = StartContinuousAsync(),
            () => Images.Count > 0 && !IsBusy && !IsContinuous);
        StopContinuousCommand = new RelayCommand(
            CancelContinuous,
            () => IsContinuous);
        ShowInputPanelCommand = new RelayCommand(ShowInputPanel);
        ShowSystemPanelCommand = new RelayCommand(ShowSystemPanel);
    }

    public ObservableCollection<SampleImageItem> Images { get; } = [];

    public RelayCommand SelectTemplateCommand { get; }
    public RelayCommand OpenFolderCommand { get; }
    public RelayCommand InspectCurrentCommand { get; }
    public RelayCommand StartContinuousCommand { get; }
    public RelayCommand StopContinuousCommand { get; }
    public RelayCommand ShowInputPanelCommand { get; }
    public RelayCommand ShowSystemPanelCommand { get; }

    public string BackendName => _backend.DisplayName;
    public string WorkspaceRoot => _options.WorkspaceRoot ?? "尚未定位仓库根目录";
    public string ControllerOutputFolder => _options.ControllerOutputFolder;
    public string CameraSourceStatus => _cameraSource.IsConfigured
        ? $"{_cameraSource.DisplayName} · 已配置"
        : $"{_cameraSource.DisplayName} · 尚未接入 SDK";
    public string CameraContractText =>
        "ICameraImageSource.CaptureAsync 返回统一的 MemoryImage；"
        + "完成相机 SDK 与分割推理适配后可直接切换图像源。";
    public string BackendContractText =>
        "IInspectionBackend 接收磁盘图像或相机内存图像，返回判定、"
        + "叠加图和总体胶路图，不把算法类型写死在界面。";

    public SampleImageItem? SelectedImage
    {
        get => _selectedImage;
        set
        {
            if (!SetProperty(ref _selectedImage, value))
                return;
            RaisePropertyChanged(nameof(HasSelection));
            InspectCurrentCommand.Refresh();
            if (value is not null)
            {
                SelectedResult = $"{value.FileName} · 等待输入后端";
                if (!_suppressSelection)
                    _ = InspectSelectedManuallyAsync();
            }
        }
    }

    public bool HasSelection => SelectedImage is not null;

    public string FolderPath
    {
        get => _folderPath;
        private set => SetProperty(ref _folderPath, value);
    }

    public string TemplatePath
    {
        get => _templatePath;
        private set => SetProperty(ref _templatePath, value);
    }

    public string TemplateName
    {
        get => _templateName;
        private set => SetProperty(ref _templateName, value);
    }

    public string TemplateStatus
    {
        get => _templateStatus;
        private set => SetProperty(ref _templateStatus, value);
    }

    public bool HasTemplate =>
        !string.IsNullOrWhiteSpace(_templateSelectionPath);

    public string FolderSummary
    {
        get => _folderSummary;
        private set => SetProperty(ref _folderSummary, value);
    }

    public string Status
    {
        get => _status;
        private set => SetProperty(ref _status, value);
    }

    public string SelectedResult
    {
        get => _selectedResult;
        private set => SetProperty(ref _selectedResult, value);
    }

    public string ProgressText
    {
        get => _progressText;
        private set => SetProperty(ref _progressText, value);
    }

    public int IntervalMs
    {
        get => _intervalMs;
        set => SetProperty(ref _intervalMs, Math.Clamp(value, 100, 30000));
    }

    public bool IsBusy
    {
        get => _isBusy;
        private set
        {
            if (!SetProperty(ref _isBusy, value))
                return;
            RefreshCommands();
        }
    }

    public bool IsContinuous
    {
        get => _isContinuous;
        private set
        {
            if (!SetProperty(ref _isContinuous, value))
                return;
            RefreshCommands();
        }
    }

    public bool IsInputPanelVisible
    {
        get => _isInputPanelVisible;
        private set => SetProperty(ref _isInputPanelVisible, value);
    }

    public bool IsSystemPanelVisible
    {
        get => _isSystemPanelVisible;
        private set => SetProperty(ref _isSystemPanelVisible, value);
    }

    public async Task LoadFolderAsync(string folder)
    {
        CancelContinuous();
        CancelSingleInspection();
        var listing = FolderImageCatalog.Open(folder);
        var items = await Task.Run(() =>
            listing.ImagePaths
                .Select(
                    (path, index) => new SampleImageItem
                    {
                        FullPath = path,
                        FileName = Path.GetFileName(path),
                        Order = index + 1,
                        Thumbnail = MemoryImageFileLoader.TryLoadThumbnail(
                            path,
                            160),
                    })
                .ToArray());

        _suppressSelection = true;
        try
        {
            Images.Clear();
            foreach (var item in items)
                Images.Add(item);
            SelectedImage = null;
        }
        finally
        {
            _suppressSelection = false;
        }

        FolderPath = listing.EffectiveFolder;
        FolderSummary = $"{Images.Count} 张可检测图像"
            + (string.Equals(
                listing.RequestedFolder,
                listing.EffectiveFolder,
                StringComparison.OrdinalIgnoreCase)
                ? ""
                : $" · 自动使用 {Path.GetFileName(listing.EffectiveFolder)} 子目录");
        ProgressText = $"0 / {Images.Count}";
        SelectedResult = Images.Count == 0
            ? "文件夹中没有支持的图像"
            : "点击任意图片送入自研缺陷检测系统";
        Status = Images.Count == 0
            ? "文件夹扫描完成，但没有可检测图像"
            : $"已加载 {Images.Count} 张图片，等待点击输入";
        RefreshCommands();
    }

    /// <summary>
    /// 选择总体模板图片。模板与样本的 route_id 一致性由检测后端在运行前校验。
    /// </summary>
    public Task LoadTemplateAsync(string imagePath)
    {
        var fullPath = Path.GetFullPath(imagePath);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException("总体模板图片不存在。", fullPath);
        if (!FolderImageCatalog.IsSupportedImage(fullPath))
            throw new NotSupportedException("总体模板只支持 PNG/JPG/BMP/TIFF 图像。");

        _templateSelectionPath = fullPath;
        TemplatePath = fullPath;
        TemplateName = $"总体模板 · {Path.GetFileName(fullPath)}";
        TemplateStatus =
            "已选择；检测时会与样本 route.json 校验，路线不一致将拒绝运行";
        RaisePropertyChanged(nameof(HasTemplate));
        RefreshCommands();
        return Task.CompletedTask;
    }

    public async Task InspectImageAsync(SampleImageItem item)
    {
        CancelContinuous();
        CancelSingleInspection();
        _singleInspectionCts = new CancellationTokenSource();
        await InspectCoreAsync(item, _singleInspectionCts.Token);
    }

    private void OpenFolder()
    {
        var dialog = new OpenFolderDialog
        {
            Title = "选择待检测图片文件夹",
            InitialDirectory = Directory.Exists(FolderPath)
                ? FolderPath
                : _options.WorkspaceRoot ?? Directory.GetCurrentDirectory(),
            Multiselect = false,
        };
        if (dialog.ShowDialog() != true)
            return;
        _ = LoadFolderSafelyAsync(dialog.FolderName);
    }

    private void SelectTemplate()
    {
        var dialog = new OpenFileDialog
        {
            Title = "选择总体胶路模板图片",
            Filter =
                "图像文件|*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff|"
                + "所有文件|*.*",
            CheckFileExists = true,
            Multiselect = false,
            InitialDirectory = Directory.Exists(FolderPath)
                ? FolderPath
                : _options.WorkspaceRoot ?? Directory.GetCurrentDirectory(),
        };
        if (dialog.ShowDialog() != true)
            return;
        try
        {
            _ = LoadTemplateAsync(dialog.FileName);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"选择总体模板失败：{ex.Message}";
        }
    }

    private async Task LoadFolderSafelyAsync(string folder)
    {
        try
        {
            Status = "正在扫描文件夹和加载缩略图…";
            await LoadFolderAsync(folder);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"打开文件夹失败：{ex.Message}";
        }
    }

    private async Task InspectSelectedManuallyAsync()
    {
        var selected = SelectedImage;
        if (selected is null)
            return;
        await InspectImageAsync(selected);
    }

    private async Task InspectCoreAsync(
        SampleImageItem item,
        CancellationToken cancellationToken)
    {
        await _inspectionGate.WaitAsync(cancellationToken);
        IsBusy = true;
        item.SetWaiting();
        SelectedResult = $"{item.FileName} · 正在运行 {_backend.DisplayName}";
        Status = $"正在输入图片：{item.FileName}";
        try
        {
            var result = await _backend.InspectAsync(
                new InspectionBackendRequest(
                    item.FileName,
                    item.FullPath,
                    TemplatePath: _templateSelectionPath),
                _options.ControllerOutputFolder,
                cancellationToken);
            var original = MemoryImageFileLoader.Load(item.FullPath);
            var overlay = MemoryImageFileLoader.Load(result.OverlayPath);
            var routeMap = MemoryImageFileLoader.Load(result.RouteMapPath);
            var frameId = unchecked(
                (1UL << 63)
                + (ulong)Interlocked.Increment(ref _localFrameSequence));
            var frame = new MemoryFrame(
                frameId,
                DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
                VerdictCode(result.Verdict),
                result.FlawCount,
                result.DefectTypes,
                original,
                overlay,
                routeMap,
                item.FileName);
            await _submitFrame(frame);
            item.SetResult(result.Verdict, result.VerdictCode);
            SelectedResult =
                $"{item.FileName} · {result.Verdict} / {result.VerdictCode}"
                + (string.IsNullOrWhiteSpace(result.Message)
                    ? ""
                    : $" · {result.Message}");
            Status =
                $"检测完成：{item.FileName} · {result.Verdict} / "
                + result.VerdictCode
                + " · 原图、叠加图和总体胶路图已送入前端";
            ProgressText = $"{item.Order} / {Images.Count}";
        }
        catch (OperationCanceledException)
        {
            item.SetWaiting();
            Status = "当前图片输入已停止";
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            item.SetError();
            SelectedResult = $"{item.FileName} · 后端调用失败";
            Status = $"检测失败：{ex.Message}";
        }
        finally
        {
            IsBusy = false;
            _inspectionGate.Release();
        }
    }

    private async Task StartContinuousAsync()
    {
        if (Images.Count == 0 || IsBusy || IsContinuous)
            return;

        CancelSingleInspection();
        _continuousCts = new CancellationTokenSource();
        var cancellationToken = _continuousCts.Token;
        IsContinuous = true;
        var startIndex = SelectedImage is null
            ? 0
            : Math.Max(0, Images.IndexOf(SelectedImage));
        try
        {
            for (var index = startIndex; index < Images.Count; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var item = Images[index];
                SetSelectedWithoutInspection(item);
                await InspectCoreAsync(item, cancellationToken);
                if (index + 1 < Images.Count)
                    await Task.Delay(IntervalMs, cancellationToken);
            }
            Status = $"连续输入完成，共检测 {Images.Count - startIndex} 张图片";
        }
        catch (OperationCanceledException)
        {
            Status = "连续输入已停止";
        }
        finally
        {
            IsContinuous = false;
            _continuousCts?.Dispose();
            _continuousCts = null;
        }
    }

    private void SetSelectedWithoutInspection(SampleImageItem item)
    {
        _suppressSelection = true;
        try
        {
            SelectedImage = item;
        }
        finally
        {
            _suppressSelection = false;
        }
    }

    private void CancelContinuous()
    {
        if (_continuousCts is null)
            return;
        _continuousCts.Cancel();
    }

    private void CancelSingleInspection()
    {
        if (_singleInspectionCts is null)
            return;
        _singleInspectionCts.Cancel();
        _singleInspectionCts.Dispose();
        _singleInspectionCts = null;
    }

    private void ShowInputPanel()
    {
        IsInputPanelVisible = true;
        IsSystemPanelVisible = false;
    }

    private void ShowSystemPanel()
    {
        IsInputPanelVisible = false;
        IsSystemPanelVisible = true;
    }

    private void RefreshCommands()
    {
        SelectTemplateCommand.Refresh();
        OpenFolderCommand.Refresh();
        InspectCurrentCommand.Refresh();
        StartContinuousCommand.Refresh();
        StopContinuousCommand.Refresh();
    }

    private static byte VerdictCode(string verdict) =>
        verdict.ToUpperInvariant() switch
        {
            "OK" => 0,
            "NG" => 1,
            _ => 2,
        };

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        CancelContinuous();
        CancelSingleInspection();
        _inspectionGate.Dispose();
        _ = _cameraSource.DisposeAsync();
    }
}
