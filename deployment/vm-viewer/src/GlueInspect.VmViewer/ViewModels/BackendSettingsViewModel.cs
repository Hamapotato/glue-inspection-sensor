using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using System.Windows.Input;
using GlueInspect.VmViewer.Models;
using GlueInspect.VmViewer.Services;
using Microsoft.Win32;

namespace GlueInspect.VmViewer.ViewModels;

/// <summary>后台参数页中的单个可调数值。</summary>
public sealed class BackendNumericParameterViewModel : ObservableObject
{
    private string _editValue;
    private string _validationError = "";

    public BackendNumericParameterViewModel(
        BackendParameterDefinition definition)
    {
        Definition = definition;
        _editValue = FormatValue(definition.DefaultValue);
    }

    public BackendParameterDefinition Definition { get; }
    public string Label => Definition.Label;
    public string Unit => Definition.Unit;
    public string Description => Definition.Description;
    public string ConfigKey => Definition.Key;
    public string DefaultText =>
        $"默认值 {FormatValue(Definition.DefaultValue)} {Definition.Unit}";
    public bool IsModified =>
        !TryGetValue(out var value, out _)
        || Math.Abs(value - Definition.DefaultValue)
            > Math.Pow(10.0, -Definition.DecimalPlaces) / 2.0;

    public string EditValue
    {
        get => _editValue;
        set
        {
            if (!SetProperty(ref _editValue, value))
                return;
            ValidationError = "";
            RaisePropertyChanged(nameof(IsModified));
        }
    }

    public string ValidationError
    {
        get => _validationError;
        private set
        {
            if (!SetProperty(ref _validationError, value))
                return;
            RaisePropertyChanged(nameof(HasValidationError));
        }
    }

    public bool HasValidationError =>
        !string.IsNullOrWhiteSpace(ValidationError);

    public bool TryGetValue(out double value, out string error)
    {
        value = 0.0;
        error = "";
        var text = EditValue.Trim().Replace(',', '.');
        if (!double.TryParse(
                text,
                NumberStyles.Float,
                CultureInfo.InvariantCulture,
                out value)
            || !double.IsFinite(value))
        {
            error = "请输入有限数值";
            ValidationError = error;
            return false;
        }
        if (Definition.DecimalPlaces == 0
            && value != Math.Truncate(value))
        {
            error = "请输入整数";
            ValidationError = error;
            return false;
        }
        if (value < Definition.Minimum || value > Definition.Maximum)
        {
            error = $"允许范围：{Format(Definition.Minimum)}～"
                + Format(Definition.Maximum);
            ValidationError = error;
            return false;
        }
        ValidationError = "";
        return true;
    }

    public void SetDefault()
    {
        EditValue = Format(Definition.DefaultValue);
        ValidationError = "";
    }

    public void SetValue(double value)
    {
        EditValue = Format(value);
        ValidationError = "";
    }

    private string Format(double value) =>
        value.ToString(
            $"F{Definition.DecimalPlaces}",
            CultureInfo.InvariantCulture);

    private string FormatValue(double value) => Format(value);
}

/// <summary>后台参数页中的一个参数分组。</summary>
public sealed class BackendParameterGroupViewModel
{
    public BackendParameterGroupViewModel(
        BackendParameterGroupDefinition definition)
    {
        Definition = definition;
        Parameters = new ObservableCollection<BackendNumericParameterViewModel>(
            definition.Parameters.Select(
                parameter => new BackendNumericParameterViewModel(parameter)));
    }

    public BackendParameterGroupDefinition Definition { get; }
    public string Title => Definition.Title;
    public string Description => Definition.Description;
    public ObservableCollection<BackendNumericParameterViewModel> Parameters
        { get; }
}

/// <summary>
/// 独立后台参数页：模型路径和边缘对检测参数集中在此页修改，保存后由
/// Python 后端在后续检测请求中读取并校验。
/// </summary>
public sealed class BackendSettingsViewModel : ObservableObject
{
    private readonly BackendSettingsStore _store;
    private readonly Func<CancellationToken, Task<BackendSettingsSchema>>
        _schemaLoader;
    private readonly string? _workspaceRoot;
    private readonly Func<string, Task>? _switchInputFolder;
    private readonly Func<string?, Task>? _selectTemplate;
    private BackendSettingsSchema? _schema;
    private readonly Dictionary<string, BackendNumericParameterViewModel>
        _parameterByKey = new(StringComparer.Ordinal);
    private string _modelPath = "";
    private string _modelPathStatus = "未读取配置";
    private bool _poseCorrectionEnabled = true;
    private bool _isOpen;
    private bool _isBusy;
    private bool _isReady;
    private string _status = "正在读取后台参数定义…";
    private string _activeInputPresetText = "当前测试对象：等待加载输入";
    private string _activeInputPresetId = "";

    public BackendSettingsViewModel(
        BackendSettingsStore store,
        Func<CancellationToken, Task<BackendSettingsSchema>> schemaLoader,
        string? workspaceRoot = null,
        Func<string, Task>? switchInputFolder = null,
        Func<string?, Task>? selectTemplate = null)
    {
        _store = store;
        _schemaLoader = schemaLoader;
        _workspaceRoot = workspaceRoot;
        _switchInputFolder = switchInputFolder;
        _selectTemplate = selectTemplate;

        OpenCommand = new RelayCommand(() => IsOpen = true);
        CloseCommand = new RelayCommand(() => IsOpen = false);
        SaveCommand = new RelayCommand(
            () => _ = SaveAsync(),
            () => IsReady && !IsBusy);
        RestoreDefaultsCommand = new RelayCommand(
            RestoreDefaults,
            () => IsReady && !IsBusy);
        BrowseModelPathCommand = new RelayCommand(
            BrowseModelPath,
            () => IsReady && !IsBusy);
        RestoreDefaultModelPathCommand = new RelayCommand(
            RestoreDefaultModelPath,
            () => IsReady && !IsBusy);
        SwitchToBf2Command = new RelayCommand(
            () => _ = SwitchInputPresetAsync(ViewerInputPresets.Bf2Id),
            () => CanSwitchInputPreset(ViewerInputPresets.Bf2Id));
        SwitchToSyntheticSamplesCommand = new RelayCommand(
            () => _ = SwitchInputPresetAsync(ViewerInputPresets.SyntheticId),
            () => CanSwitchInputPreset(ViewerInputPresets.SyntheticId));
        SwitchToGeneratedTestSetCommand = new RelayCommand(
            () => _ = SwitchInputPresetAsync(
                ViewerInputPresets.GeneratedTestSetId),
            () => CanSwitchInputPreset(
                ViewerInputPresets.GeneratedTestSetId));
    }

    public ObservableCollection<BackendParameterGroupViewModel> Groups { get; }
        = [];

    public RelayCommand OpenCommand { get; }
    public RelayCommand CloseCommand { get; }
    public RelayCommand SaveCommand { get; }
    public RelayCommand RestoreDefaultsCommand { get; }
    public RelayCommand BrowseModelPathCommand { get; }
    public RelayCommand RestoreDefaultModelPathCommand { get; }
    public RelayCommand SwitchToBf2Command { get; }
    public RelayCommand SwitchToSyntheticSamplesCommand { get; }
    public RelayCommand SwitchToGeneratedTestSetCommand { get; }

    public bool IsOpen
    {
        get => _isOpen;
        set => SetProperty(ref _isOpen, value);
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

    public bool IsNotBusy => !IsBusy;

    public bool IsReady
    {
        get => _isReady;
        private set
        {
            if (!SetProperty(ref _isReady, value))
                return;
            RefreshCommands();
        }
    }

    public string Status
    {
        get => _status;
        private set => SetProperty(ref _status, value);
    }

    public string ActiveInputPresetText
    {
        get => _activeInputPresetText;
        private set => SetProperty(ref _activeInputPresetText, value);
    }

    public bool IsBf2PresetActive =>
        _activeInputPresetId == ViewerInputPresets.Bf2Id;

    public bool IsSyntheticPresetActive =>
        _activeInputPresetId == ViewerInputPresets.SyntheticId;

    public bool IsGeneratedTestSetPresetActive =>
        _activeInputPresetId == ViewerInputPresets.GeneratedTestSetId;

    public string ModelPath
    {
        get => _modelPath;
        set
        {
            if (!SetProperty(ref _modelPath, value))
                return;
            RefreshModelPathStatus();
        }
    }

    public string ModelPathStatus
    {
        get => _modelPathStatus;
        private set => SetProperty(ref _modelPathStatus, value);
    }

    public bool PoseCorrectionEnabled
    {
        get => _poseCorrectionEnabled;
        set => SetProperty(ref _poseCorrectionEnabled, value);
    }

    public bool HasGroups => Groups.Count > 0;
    public string SettingsPath => _store.SettingsPath;

    public async Task InitializeAsync()
    {
        if (IsBusy || IsReady)
            return;
        IsBusy = true;
        Status = "正在读取 configs/default.yaml 中的后台参数基线…";
        try
        {
            var schema = await _schemaLoader(CancellationToken.None);
            BuildDefaults(schema);

            BackendSettingsSnapshot? saved = null;
            string? loadWarning = null;
            try
            {
                saved = await _store.LoadAsync();
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                loadWarning = $"已保存参数无法读取，暂用配置初始值：{ex.Message}";
            }

            var loadedSavedSettings = false;
            var ignoredLegacyModelPath = false;
            if (saved is not null)
            {
                ignoredLegacyModelPath = IsLegacyNonMaskModelPath(
                    saved.ModelPath);
                loadedSavedSettings = ApplySnapshot(saved);
                if (!loadedSavedSettings)
                {
                    Status = "已保存参数与当前字段定义不兼容，暂用配置初始值";
                }
            }

            IsReady = true;
            Status = loadWarning
                ?? (loadedSavedSettings
                    ? ignoredLegacyModelPath
                        ? "已恢复其他后台参数；旧 RPN/VM 模型路径已忽略，"
                            + "当前使用 BF2 mask.onnx 默认模型"
                        : "已恢复上次保存的后台参数"
                    : "当前使用配置初始值；修改后点击“保存并应用”");
            RefreshModelPathStatus();
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            IsReady = false;
            Status = $"后台参数定义读取失败：{ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    private void BuildDefaults(BackendSettingsSchema schema)
    {
        _schema = schema;
        Groups.Clear();
        _parameterByKey.Clear();
        foreach (var group in schema.Groups)
        {
            var parameterGroup = new BackendParameterGroupViewModel(group);
            Groups.Add(parameterGroup);
            foreach (var parameter in parameterGroup.Parameters)
                _parameterByKey.Add(parameter.Definition.Key, parameter);
        }

        ModelPath = DefaultModelPath;
        PoseCorrectionEnabled = schema.PoseCorrection.DefaultValue;
        RaisePropertyChanged(nameof(HasGroups));
        RefreshModelPathStatus();
    }

    private bool ApplySnapshot(BackendSettingsSnapshot snapshot)
    {
        if (snapshot.Values.Keys.Any(key => !_parameterByKey.ContainsKey(key)))
            return false;

        ModelPath = string.IsNullOrWhiteSpace(snapshot.ModelPath)
            || IsLegacyNonMaskModelPath(snapshot.ModelPath)
            ? DefaultModelPath
            : snapshot.ModelPath;
        PoseCorrectionEnabled = snapshot.PoseCorrectionEnabled;
        foreach (var item in _parameterByKey)
        {
            if (snapshot.Values.TryGetValue(item.Key, out var value))
                item.Value.SetValue(value);
            else
                item.Value.SetDefault();
        }
        return true;
    }

    private void RestoreDefaults()
    {
        if (_schema is null)
            return;
        foreach (var parameter in _parameterByKey.Values)
            parameter.SetDefault();
        ModelPath = DefaultModelPath;
        PoseCorrectionEnabled = _schema.PoseCorrection.DefaultValue;
        Status = "已恢复配置初始值；点击“保存并应用”后生效";
    }

    /// <summary>由输入控制端在每次成功加载目录后同步当前数据集预设。</summary>
    public void TrackActiveInputFolder(string folder)
    {
        var presetId = ViewerInputPresets.MatchId(_workspaceRoot, folder);
        _activeInputPresetId = presetId ?? "";
        RaisePropertyChanged(nameof(IsBf2PresetActive));
        RaisePropertyChanged(nameof(IsSyntheticPresetActive));
        RaisePropertyChanged(nameof(IsGeneratedTestSetPresetActive));
        ActiveInputPresetText = presetId switch
        {
            ViewerInputPresets.Bf2Id =>
                "当前测试对象：BF2-F491 实拍样本（模型 BF2 mask.onnx）",
            ViewerInputPresets.SyntheticId =>
                "当前测试对象：自生成胶路样本（模型 route mask.onnx）",
            ViewerInputPresets.GeneratedTestSetId =>
                "当前测试对象：生成测试集 route-set-01 / occasional"
                + "（route 模型掩膜 + 总体胶路检测）",
            _ => "当前测试对象：自定义样本文件夹",
        };
    }

    private bool CanSwitchInputPreset(string presetId)
    {
        if (!IsReady || IsBusy || _switchInputFolder is null)
            return false;
        var folder = ResolveInputPresetFolder(presetId);
        if (string.IsNullOrWhiteSpace(folder) || !Directory.Exists(folder))
            return false;
        var template = ResolveInputPresetTemplatePath(presetId);
        return presetId != ViewerInputPresets.GeneratedTestSetId
            || !string.IsNullOrWhiteSpace(template)
                && File.Exists(template);
    }

    private async Task SwitchInputPresetAsync(string presetId)
    {
        if (!IsReady || IsBusy || _switchInputFolder is null)
            return;

        var folder = ResolveInputPresetFolder(presetId);
        if (string.IsNullOrWhiteSpace(folder) || !Directory.Exists(folder))
        {
            Status = presetId switch
            {
                ViewerInputPresets.Bf2Id =>
                    "BF2 实拍样本目录不存在，请检查仓库资产",
                ViewerInputPresets.SyntheticId =>
                    "自生成样本目录不存在，请先运行样本生成脚本",
                ViewerInputPresets.GeneratedTestSetId =>
                    "生成测试集目录不存在，请先运行样本生成脚本",
                _ => "预设目录不存在",
            };
            return;
        }

        FolderImageListing listing;
        try
        {
            listing = FolderImageCatalog.Open(folder);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"扫描预设样本目录失败：{ex.Message}";
            return;
        }
        if (listing.ImagePaths.Count == 0)
        {
            Status = presetId switch
            {
                ViewerInputPresets.Bf2Id =>
                    "BF2 预设目录中没有可检测图像",
                ViewerInputPresets.SyntheticId =>
                    "自生成样本预设中没有可检测的 frames 原图",
                ViewerInputPresets.GeneratedTestSetId =>
                    "生成测试集 occasional 中没有可检测的 frames 原图",
                _ => "预设目录中没有可检测图像",
            };
            return;
        }

        var presetTemplatePath = ResolveInputPresetTemplatePath(presetId);
        if (presetId == ViewerInputPresets.GeneratedTestSetId
            && (string.IsNullOrWhiteSpace(presetTemplatePath)
                || !File.Exists(presetTemplatePath)))
        {
            Status = "生成测试集配套总体模板不存在";
            return;
        }
        var presetModelPath = ResolveInputPresetModelPath(presetId);
        if (string.IsNullOrWhiteSpace(presetModelPath)
            || !File.Exists(presetModelPath))
        {
            Status = presetId switch
            {
                ViewerInputPresets.Bf2Id => "BF2 默认掩膜模型不存在",
                ViewerInputPresets.SyntheticId =>
                    "自生成胶路模型不存在，请先完成训练和 ONNX 导出",
                ViewerInputPresets.GeneratedTestSetId =>
                    "生成测试集使用的胶路模型不存在，请先完成训练和 ONNX 导出",
                _ => "预设模型不存在",
            };
            return;
        }
        var previousModelPath = ModelPath;
        ModelPath = presetModelPath;
        if (!TryCreateSnapshot(out var snapshot, out var error))
        {
            ModelPath = previousModelPath;
            Status = $"无法应用预设：{error}";
            return;
        }

        IsBusy = true;
        try
        {
            await _store.SaveAsync(snapshot);
            ModelPath = snapshot.ModelPath ?? DefaultModelPath;
            await _switchInputFolder(folder);
            if (_selectTemplate is not null)
                await _selectTemplate(presetTemplatePath);
            TrackActiveInputFolder(folder);
            Status = presetId switch
            {
                ViewerInputPresets.Bf2Id =>
                    $"已一键切换到 BF2-F491 实拍样本 · "
                    + $"{listing.ImagePaths.Count} 张；"
                    + "模型已恢复为 BF2 mask.onnx；无模板掩膜识别",
                ViewerInputPresets.SyntheticId =>
                    $"已一键切换到自生成胶路样本 · "
                    + $"{listing.ImagePaths.Count} 张；"
                    + "模型已切换为 route mask.onnx；无模板掩膜识别",
                ViewerInputPresets.GeneratedTestSetId =>
                    $"已一键切换到生成测试集 occasional · "
                    + $"{listing.ImagePaths.Count} 张；"
                    + "已选择 route-set-01 总体模板；"
                    + "点击图片或从头连续执行将用模型掩膜运行总体胶路检测",
                _ => "已切换输入预设",
            };
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"切换输入预设失败：{ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    private string? ResolveInputPresetFolder(string presetId) =>
        presetId switch
        {
            ViewerInputPresets.Bf2Id =>
                ViewerInputPresets.ResolveBf2Folder(_workspaceRoot),
            ViewerInputPresets.SyntheticId =>
                ViewerInputPresets.ResolveSyntheticSamplesFolder(_workspaceRoot),
            ViewerInputPresets.GeneratedTestSetId =>
                ViewerInputPresets.ResolveGeneratedTestSetFolder(_workspaceRoot),
            _ => null,
        };

    private string? ResolveInputPresetModelPath(string presetId) =>
        presetId switch
        {
            ViewerInputPresets.Bf2Id => DefaultModelPath,
            ViewerInputPresets.SyntheticId =>
                ViewerInputPresets.ResolveSyntheticMaskModel(_workspaceRoot),
            ViewerInputPresets.GeneratedTestSetId =>
                ViewerInputPresets.ResolveSyntheticMaskModel(_workspaceRoot),
            _ => null,
        };

    private string? ResolveInputPresetTemplatePath(string presetId) =>
        presetId == ViewerInputPresets.GeneratedTestSetId
            ? ViewerInputPresets.ResolveGeneratedTestSetTemplate(_workspaceRoot)
            : null;

    private async Task SaveAsync()
    {
        if (!IsReady || IsBusy)
            return;

        if (!TryCreateSnapshot(out var snapshot, out var error))
        {
            Status = error;
            return;
        }

        IsBusy = true;
        try
        {
            await _store.SaveAsync(snapshot);
            ModelPath = snapshot.ModelPath ?? DefaultModelPath;
            Status = $"参数已保存并应用到后续检测 · {DateTime.Now:HH:mm:ss}";
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Status = $"保存后台参数失败：{ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    private bool TryCreateSnapshot(
        out BackendSettingsSnapshot snapshot,
        out string error)
    {
        snapshot = null!;
        error = "";
        var values = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (var item in _parameterByKey)
        {
            if (!item.Value.TryGetValue(out var value, out var valueError))
            {
                error = $"参数“{item.Value.Label}”无效：{valueError}";
                return false;
            }
            values[item.Key] = value;
        }

        if (values[
                "route_inspection.decide.width_low_ratio"]
            >= values[
                "route_inspection.decide.width_high_ratio"])
        {
            error = "“过窄判定下限比”必须小于“过宽判定上限比”";
            return false;
        }

        var modelPathText = string.IsNullOrWhiteSpace(ModelPath)
            ? DefaultModelPath
            : ModelPath.Trim();
        string? normalizedModelPath = null;
        if (!string.IsNullOrWhiteSpace(modelPathText))
        {
            try
            {
                normalizedModelPath = Path.GetFullPath(modelPathText);
            }
            catch (Exception ex) when (
                ex is ArgumentException
                    or NotSupportedException
                    or PathTooLongException)
            {
                error = $"模型路径无效：{ex.Message}";
                return false;
            }
            if (!File.Exists(normalizedModelPath))
            {
                error = $"模型文件不存在：{normalizedModelPath}";
                return false;
            }
            if (!string.Equals(
                    Path.GetExtension(normalizedModelPath),
                    ".onnx",
                    StringComparison.OrdinalIgnoreCase))
            {
                error =
                    "Windows 识别前端只加载 ONNX 掩膜模型；"
                    + "RKNN 文件仅供 RK3588 板端使用";
                return false;
            }
        }

        snapshot = new BackendSettingsSnapshot
        {
            SchemaVersion = 1,
            ModelPath = normalizedModelPath,
            PoseCorrectionEnabled = PoseCorrectionEnabled,
            Values = values,
        };
        return true;
    }

    private void BrowseModelPath()
    {
        var dialog = new OpenFileDialog
        {
            Title = "选择 BF2 胶条像素分割模型（Windows 使用 ONNX）",
            Filter =
                "ONNX 分割模型 (*.onnx)|*.onnx|"
                + "RK3588 部署模型 (*.rknn)|*.rknn|"
                + "所有文件 (*.*)|*.*",
            CheckFileExists = true,
            Multiselect = false,
        };
        if (dialog.ShowDialog() == true)
            ModelPath = dialog.FileName;
    }

    private void RestoreDefaultModelPath()
    {
        ModelPath = DefaultModelPath;
        Status = "已填入默认模型路径；点击“保存并应用”后生效";
    }

    private static bool IsLegacyNonMaskModelPath(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return false;
        var path = value.Trim();
        var fileName = Path.GetFileName(path);
        if (fileName.Equals("rpn.onnx", StringComparison.OrdinalIgnoreCase)
            || fileName.Equals(
                "rpn-static.onnx",
                StringComparison.OrdinalIgnoreCase)
            || fileName.Equals(
                "rpn-fp16.rknn",
                StringComparison.OrdinalIgnoreCase)
            || fileName.Equals(
                "rpn-int8.rknn",
                StringComparison.OrdinalIgnoreCase))
            return true;
        var extension = Path.GetExtension(path);
        return extension.Equals(".bin", StringComparison.OrdinalIgnoreCase)
            || extension.Equals(".rknn", StringComparison.OrdinalIgnoreCase);
    }

    private void RefreshModelPathStatus()
    {
        var defaultModelPath = DefaultModelPath;
        if (string.IsNullOrWhiteSpace(ModelPath))
        {
            ModelPathStatus =
                "未填写模型路径；保存时将使用配置默认模型";
            return;
        }
        var modelPath = ModelPath.Trim();
        if (!File.Exists(modelPath))
        {
            ModelPathStatus = "模型文件不存在；保存前请重新选择";
            return;
        }
        if (!string.Equals(
                Path.GetExtension(modelPath),
                ".onnx",
                StringComparison.OrdinalIgnoreCase))
        {
            ModelPathStatus =
                "当前 Windows 前端不能运行该格式；请选择 mask.onnx"
                + "（RKNN 仅用于 RK3588 板端）";
            return;
        }
        ModelPathStatus = string.Equals(
            modelPath,
            defaultModelPath,
            StringComparison.OrdinalIgnoreCase)
            ? "默认模型文件存在；未修改路径时保存将继续保留此路径"
            : "模型文件存在；未修改路径时保存将继续保留上次使用的路径";
    }

    private string DefaultModelPath => _schema?.ModelPath.DefaultValue ?? "";

    private void RefreshCommands()
    {
        OpenCommand.Refresh();
        SaveCommand.Refresh();
        RestoreDefaultsCommand.Refresh();
        BrowseModelPathCommand.Refresh();
        RestoreDefaultModelPathCommand.Refresh();
        SwitchToBf2Command.Refresh();
        SwitchToSyntheticSamplesCommand.Refresh();
        SwitchToGeneratedTestSetCommand.Refresh();
    }
}
