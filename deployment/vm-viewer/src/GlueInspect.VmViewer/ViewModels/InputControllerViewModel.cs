using System.Collections.ObjectModel;
using System.IO;
using System.Windows;
using GlueInspect.VmViewer.Models;
using GlueInspect.VmViewer.Services;
using Microsoft.Win32;

namespace GlueInspect.VmViewer.ViewModels;

/// <summary>
/// 输入控制端：扫描图片文件夹、选择单张、连续送入掩膜后端并刷新结果。
/// 当前模式不选择或不携带总体模板，也不把像素识别结果伪装成 OK/NG。
/// </summary>
public sealed class InputControllerViewModel : ObservableObject, IDisposable
{
    private readonly ViewerOptions _options;
    private readonly IInspectionBackend _backend;
    private readonly Func<MemoryFrame, Task> _submitFrame;
    private readonly ICameraImageSource _cameraSource;
    private readonly Func<Task> _clearApprovedWorkpiece;
    private readonly IIndustrialPcSignalSender _industrialPcSignal;
    private readonly InputSelectionStore _selectionStore;
    private readonly SemaphoreSlim _inspectionGate = new(1, 1);
    private CancellationTokenSource? _continuousCts;
    private CancellationTokenSource? _singleInspectionCts;
    private SampleImageItem? _selectedImage;
    private string _folderPath = "尚未选择图像文件夹";
    private string _folderSummary = "打开包含 PNG/JPG 等图像的目录";
    private string _templatePath = "胶条识别测试不加载总体模板";
    private string _templateName = "当前模式不使用模板";
    private string _templateStatus = "只测试胶条像素识别";
    private string? _templateSelectionPath;
    private string _status = "等待选择图像文件夹";
    private string _selectedResult = "选择一张图片开始检测";
    private string _progressText = "0 / 0";
    private bool _isBusy;
    private bool _isContinuous;
    private bool _suppressSelection;
    private bool _isInputPanelVisible = true;
    private bool _isSystemPanelVisible;
    private bool _isCameraPanelVisible;
    private bool _isAwaitingReview;
    private bool _isReviewBusy;
    private string _reviewStatus =
        "从头连续执行完文件夹全部图片后，可选择人工确认结果";
    private string _reviewDecisionText = "等待工件完成";
    private bool _disposed;
    private long _localFrameSequence;

    public InputControllerViewModel(
        ViewerOptions options,
        IInspectionBackend backend,
        Func<MemoryFrame, Task> submitFrame,
        ICameraImageSource? cameraSource = null,
        Func<Task>? clearApprovedWorkpiece = null,
        IIndustrialPcSignalSender? industrialPcSignal = null,
        InputSelectionStore? selectionStore = null)
    {
        _options = options;
        _backend = backend;
        _submitFrame = submitFrame;
        _cameraSource = cameraSource ?? new NotConfiguredCameraImageSource();
        _clearApprovedWorkpiece =
            clearApprovedWorkpiece ?? (() => Task.CompletedTask);
        _industrialPcSignal =
            industrialPcSignal ?? new ReservedIndustrialPcSignalSender();
        _selectionStore = selectionStore ?? new InputSelectionStore();

        SelectTemplateCommand = new RelayCommand(
            SelectTemplate,
            () => !IsBusy && !IsContinuous && !IsAwaitingReview);
        OpenFolderCommand = new RelayCommand(
            OpenFolder,
            () => !IsBusy && !IsContinuous && !IsAwaitingReview);
        InspectCurrentCommand = new RelayCommand(
            () => _ = InspectSelectedManuallyAsync(),
            () => SelectedImage is not null
                && !IsBusy
                && !IsContinuous
                && !IsAwaitingReview);
        StartContinuousCommand = new RelayCommand(
            () => _ = StartContinuousAsync(),
            () => Images.Count > 0
                && !IsBusy
                && !IsContinuous
                && !IsAwaitingReview);
        StopContinuousCommand = new RelayCommand(
            CancelContinuous,
            () => IsContinuous);
        ShowInputPanelCommand = new RelayCommand(ShowInputPanel);
        ShowSystemPanelCommand = new RelayCommand(ShowSystemPanel);
        ShowCameraPanelCommand = new RelayCommand(ShowCameraPanel);
        ApproveReviewCommand = new RelayCommand(
            () => _ = SubmitReviewAsync(approve: true),
            () => IsAwaitingReview && !IsReviewBusy);
        RejectReviewCommand = new RelayCommand(
            () => _ = SubmitReviewAsync(approve: false),
            () => IsAwaitingReview && !IsReviewBusy);
    }

    public ObservableCollection<SampleImageItem> Images { get; } = [];
    public event Action<string>? FolderLoaded;

    public RelayCommand SelectTemplateCommand { get; }
    public RelayCommand OpenFolderCommand { get; }
    public RelayCommand InspectCurrentCommand { get; }
    public RelayCommand StartContinuousCommand { get; }
    public RelayCommand StopContinuousCommand { get; }
    public RelayCommand ShowInputPanelCommand { get; }
    public RelayCommand ShowSystemPanelCommand { get; }
    public RelayCommand ShowCameraPanelCommand { get; }
    public RelayCommand ApproveReviewCommand { get; }
    public RelayCommand RejectReviewCommand { get; }

    public string BackendName => _backend.DisplayName;
    public string? TemplateSelectionPath => _templateSelectionPath;
    public string WorkspaceRoot => _options.WorkspaceRoot ?? "尚未定位仓库根目录";
    public string ControllerOutputFolder => _options.ControllerOutputFolder;
    public string CameraSourceStatus =>
        "海康 USB3 相机由「相机控制」页独立启动和管理";
    public string CameraContractText =>
        "电脑控制的连续画面只更新原图预览；工控机 Line2 触发帧以 "
        + "MemoryImage 进入检测队列并执行当前胶条掩膜识别；"
        + "当前只显示像素识别结果，不输出缺陷 OK/NG。";
    public string BackendContractText =>
        "IInspectionBackend 接收磁盘图像或相机内存图像，返回判定、"
        + "胶条掩膜图和模型诊断；当前识别模式不使用总体模板。";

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
                if (!_suppressSelection && !IsAwaitingReview)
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

    public bool IsAwaitingReview
    {
        get => _isAwaitingReview;
        private set
        {
            if (!SetProperty(ref _isAwaitingReview, value))
                return;
            RefreshCommands();
        }
    }

    public bool IsReviewBusy
    {
        get => _isReviewBusy;
        private set
        {
            if (!SetProperty(ref _isReviewBusy, value))
                return;
            RefreshCommands();
        }
    }

    public string ReviewStatus
    {
        get => _reviewStatus;
        private set => SetProperty(ref _reviewStatus, value);
    }

    public string ReviewDecisionText
    {
        get => _reviewDecisionText;
        private set => SetProperty(ref _reviewDecisionText, value);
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

    public bool IsCameraPanelVisible
    {
        get => _isCameraPanelVisible;
        private set => SetProperty(ref _isCameraPanelVisible, value);
    }

    public async Task LoadFolderAsync(string folder)
    {
        CancelContinuous();
        CancelSingleInspection();
        IsAwaitingReview = false;
        IsReviewBusy = false;
        ReviewStatus =
            "从头连续执行完文件夹全部图片后，可选择人工确认结果";
        ReviewDecisionText = "等待工件完成";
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

        // 界面保留用户选择的样本集根目录；子目录 frames 只作为实际图像来源。
        FolderPath = listing.RequestedFolder;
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
            : HasTemplate
                ? "点击任意图片执行总体胶路检测"
                : "点击任意图片执行胶条像素识别";
        Status = Images.Count == 0
            ? "文件夹扫描完成，但没有可检测图像"
            : $"已加载 {Images.Count} 张图片，等待点击输入";
        RefreshCommands();
        FolderLoaded?.Invoke(FolderPath);
        await PersistSelectionsBestEffortAsync();
    }

    /// <summary>
    /// 恢复本机上次选择的图像文件夹和有效总体模板。
    /// </summary>
    public async Task RestoreLastSelectionsAsync()
    {
        InputSelectionSnapshot snapshot;
        try
        {
            snapshot = await _selectionStore.LoadAsync();
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"读取上次输入路径失败：{ex.Message}";
            return;
        }

        var restoredFolder = false;
        var folderProblem = false;

        if (!string.IsNullOrWhiteSpace(snapshot.FolderPath))
        {
            try
            {
                await LoadFolderAsync(snapshot.FolderPath);
                restoredFolder = true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                folderProblem = true;
                FolderPath = snapshot.FolderPath;
                FolderSummary = "上次样本文件夹路径不可用";
                Status = $"上次样本文件夹不可用：{ex.Message}";
            }
        }

        var restoredTemplate = false;
        var templateProblem = false;
        if (!string.IsNullOrWhiteSpace(snapshot.TemplatePath))
        {
            try
            {
                await LoadTemplateAsync(snapshot.TemplatePath);
                restoredTemplate = true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                templateProblem = true;
                await ClearTemplateAsync();
                Status = $"上次总体模板不可用：{ex.Message}";
            }
        }

        if (restoredFolder)
        {
            Status = restoredTemplate
                ? "已恢复上次图像文件夹和总体模板"
                : templateProblem
                    ? Status
                    : "已恢复上次图像文件夹";
        }
        else if (folderProblem)
        {
            Status = "上次图像文件夹已不可用，请重新选择";
        }

        // 用当前仍然有效的路径覆盖失效旧值，避免每次启动重复报同一错误。
        await PersistSelectionsBestEffortAsync();
    }

    /// <summary>
    /// 选择总体模板图片。模板与样本的 route_id 一致性由检测后端在运行前校验。
    /// </summary>
    public Task LoadTemplateAsync(string imagePath)
    {
        var fullPath = Path.GetFullPath(imagePath);
        ApplyTemplateSelection(fullPath, restored: false);
        return PersistSelectionsBestEffortAsync();
    }

    /// <summary>切回无模板识别模式并清除已选总体模板。</summary>
    public Task ClearTemplateAsync()
    {
        _templateSelectionPath = null;
        TemplatePath = "胶条识别测试不加载总体模板";
        TemplateName = "当前模式不使用模板";
        TemplateStatus = "只测试胶条像素识别";
        if (SelectedImage is null && Images.Count > 0)
            SelectedResult = "点击任意图片执行胶条像素识别";
        RaisePropertyChanged(nameof(HasTemplate));
        RefreshCommands();
        return PersistSelectionsBestEffortAsync();
    }

    private void ApplyTemplateSelection(string imagePath, bool restored)
    {
        var fullPath = Path.GetFullPath(imagePath);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException("总体模板图片不存在。", fullPath);
        if (!FolderImageCatalog.IsSupportedImage(fullPath))
            throw new NotSupportedException(
                "总体模板只支持 PNG/JPG/BMP/TIFF 图像。");

        _templateSelectionPath = fullPath;
        TemplatePath = fullPath;
        TemplateName = $"总体模板 · {Path.GetFileName(fullPath)}";
        TemplateStatus = restored
            ? "已恢复上次选择；检测时会与样本 route.json 校验"
            : "已选择；检测时会与样本 route.json 校验，路线不一致将拒绝运行";
        if (SelectedImage is null && Images.Count > 0)
            SelectedResult = "点击任意图片执行总体胶路检测";
        RaisePropertyChanged(nameof(HasTemplate));
        RefreshCommands();
    }

    private async Task PersistSelectionsBestEffortAsync()
    {
        var snapshot = new InputSelectionSnapshot(
            !string.IsNullOrWhiteSpace(_templateSelectionPath)
            && File.Exists(_templateSelectionPath)
                ? Path.GetFullPath(_templateSelectionPath)
                : null,
            Directory.Exists(FolderPath)
                ? Path.GetFullPath(FolderPath)
                : null);
        try
        {
            await _selectionStore.SaveAsync(snapshot);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status =
                $"{Status}；上次输入路径保存失败：{ex.Message}";
        }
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
            var auxiliaryPath =
                result.AuxiliaryImagePath ?? result.RouteMapPath;
            if (string.IsNullOrWhiteSpace(auxiliaryPath))
                throw new InvalidDataException(
                    "胶条识别结果缺少掩膜图。");
            var routeMap = MemoryImageFileLoader.Load(auxiliaryPath);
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
                    : $" · {result.Message}")
                + (string.IsNullOrWhiteSpace(result.Diagnostics)
                    ? ""
                    : $" · {result.Diagnostics}");
            Status =
                $"检测完成：{item.FileName} · {result.Verdict} / "
                + result.VerdictCode
                + " · 原图、识别叠加图和胶条掩膜已送入前端"
                + (string.IsNullOrWhiteSpace(result.Diagnostics)
                    ? ""
                    : $" · {result.Diagnostics}");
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
        ReviewDecisionText = "连续执行中，尚未形成人工确认结论";
        ReviewStatus = "始终从文件夹第 1 张开始，逐张检测，无时间间隔";
        try
        {
            for (var index = 0; index < Images.Count; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var item = Images[index];
                SetSelectedWithoutInspection(item);
                await InspectCoreAsync(item, cancellationToken);
                cancellationToken.ThrowIfCancellationRequested();
            }
            IsAwaitingReview = true;
            ProgressText = $"{Images.Count} / {Images.Count} · 工件完成";
            ReviewDecisionText = "工件连续检测完成，等待人工判断";
            ReviewStatus =
                $"已按文件名从第 1 张执行到第 {Images.Count} 张；"
                + "请选择“通过”或“不通过”";
            Status =
                $"连续执行完成，共检测 {Images.Count} 张图片；"
                + "工件结束，等待人工确认结果";
        }
        catch (OperationCanceledException)
        {
            ReviewDecisionText = "连续执行被手动停止，未形成工件结论";
            ReviewStatus = "未执行到最后一张，不进入人工确认";
            Status = "连续执行已手动停止，不视为工件完成";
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

    private async Task SubmitReviewAsync(bool approve)
    {
        if (!IsAwaitingReview || IsReviewBusy)
            return;

        IsReviewBusy = true;
        try
        {
            if (approve)
            {
                ReviewDecisionText = "人工判断：通过，正在清除本轮矩阵和历史";
                ReviewStatus = "通过后会清空 OK/NG 矩阵、统计和本地 NG 历史";
                await _clearApprovedWorkpiece();
                IsAwaitingReview = false;
                ReviewDecisionText = "人工确认：通过";
                ReviewStatus =
                    "已清除 OK/NG 矩阵、统计和本地 NG 历史；可开始下一工件";
                Status = "人工确认通过：矩阵与本地 NG 历史已清除，可开始下一工件";
                return;
            }

            var context = BuildReviewContext();
            ReviewDecisionText = "人工判断：不通过，正在调用工控机信号接口";
            await _industrialPcSignal.SendWorkpieceFailedAsync(context);
            IsAwaitingReview = false;
            if (_industrialPcSignal.IsConfigured)
            {
                ReviewDecisionText = "人工确认：不通过，工控机信号已发送";
                ReviewStatus =
                    "矩阵、统计和本地 NG 历史均保留；"
                    + $"{_industrialPcSignal.DisplayName} 已调用";
                Status = "人工确认不通过：已向工控机发送不通过信号，本轮数据保留";
            }
            else
            {
                ReviewDecisionText =
                    "人工确认：不通过（工控机发送通道尚未配置）";
                ReviewStatus =
                    "矩阵、统计和本地 NG 历史均保留；"
                    + "已调用 IIndustrialPcSignalSender 接口，"
                    + "但当前占位实现未实际发送信号";
                Status =
                    "人工确认不通过：已调用工控机信号接口，"
                    + "当前未配置实际发送通道；本轮矩阵和历史保留";
            }
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            ReviewDecisionText = approve
                ? "确认通过失败"
                : "确认不通过失败";
            ReviewStatus =
                $"人工确认动作未完成：{ex.Message}；仍可重新选择";
            Status = ReviewStatus;
        }
        finally
        {
            IsReviewBusy = false;
        }
    }

    private WorkpieceReviewContext BuildReviewContext()
    {
        var normalized = Images
            .Select(item => item.Verdict.Trim().ToUpperInvariant())
            .ToArray();
        return new WorkpieceReviewContext(
            FolderPath,
            Images.Count,
            normalized.Count(verdict => verdict == "OK"),
            normalized.Count(verdict => verdict == "NG"),
            normalized.Count(verdict => verdict is not "OK" and not "NG"),
            normalized.Count(verdict => verdict == "ERROR"),
            DateTimeOffset.Now);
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
        IsCameraPanelVisible = false;
    }

    private void ShowSystemPanel()
    {
        IsInputPanelVisible = false;
        IsSystemPanelVisible = true;
        IsCameraPanelVisible = false;
    }

    private void ShowCameraPanel()
    {
        IsInputPanelVisible = false;
        IsSystemPanelVisible = false;
        IsCameraPanelVisible = true;
    }

    private void RefreshCommands()
    {
        SelectTemplateCommand.Refresh();
        OpenFolderCommand.Refresh();
        InspectCurrentCommand.Refresh();
        StartContinuousCommand.Refresh();
        StopContinuousCommand.Refresh();
        ApproveReviewCommand.Refresh();
        RejectReviewCommand.Refresh();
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
