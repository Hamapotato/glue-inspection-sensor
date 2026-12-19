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

    public BackendSettingsViewModel(
        BackendSettingsStore store,
        Func<CancellationToken, Task<BackendSettingsSchema>> schemaLoader)
    {
        _store = store;
        _schemaLoader = schemaLoader;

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
    }

    public ObservableCollection<BackendParameterGroupViewModel> Groups { get; }
        = [];

    public RelayCommand OpenCommand { get; }
    public RelayCommand CloseCommand { get; }
    public RelayCommand SaveCommand { get; }
    public RelayCommand RestoreDefaultsCommand { get; }
    public RelayCommand BrowseModelPathCommand { get; }
    public RelayCommand RestoreDefaultModelPathCommand { get; }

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
            if (saved is not null)
            {
                loadedSavedSettings = ApplySnapshot(saved);
                if (!loadedSavedSettings)
                {
                    Status = "已保存参数与当前字段定义不兼容，暂用配置初始值";
                }
            }

            IsReady = true;
            Status = loadWarning
                ?? (loadedSavedSettings
                    ? "已恢复上次保存的后台参数"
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

    private async Task SaveAsync()
    {
        if (!IsReady || IsBusy)
            return;

        var values = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (var item in _parameterByKey)
        {
            if (!item.Value.TryGetValue(out var value, out var error))
            {
                Status = $"参数“{item.Value.Label}”无效：{error}";
                return;
            }
            values[item.Key] = value;
        }

        if (values[
                "route_inspection.decide.width_low_ratio"]
            >= values[
                "route_inspection.decide.width_high_ratio"])
        {
            Status = "“过窄判定下限比”必须小于“过宽判定上限比”";
            return;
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
                Status = $"模型路径无效：{ex.Message}";
                return;
            }
            if (!File.Exists(normalizedModelPath))
            {
                Status = $"模型文件不存在：{normalizedModelPath}";
                return;
            }
        }

        IsBusy = true;
        try
        {
            await _store.SaveAsync(
                new BackendSettingsSnapshot
                {
                    SchemaVersion = 1,
                    ModelPath = normalizedModelPath,
                    PoseCorrectionEnabled = PoseCorrectionEnabled,
                    Values = values,
                });
            ModelPath = normalizedModelPath ?? DefaultModelPath;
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

    private void BrowseModelPath()
    {
        var dialog = new OpenFileDialog
        {
            Title = "选择胶条分割模型文件",
            Filter =
                "模型文件 (*.onnx;*.pt;*.pth;*.bin;*.engine)|"
                + "*.onnx;*.pt;*.pth;*.bin;*.engine|"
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
    }
}
