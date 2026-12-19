namespace GlueInspect.VmViewer.Services;

/// <summary>后台参数页的一份完整字段定义，默认值来自仓库 YAML 基线。</summary>
public sealed record BackendSettingsSchema(
    int SchemaVersion,
    BackendModelPathDefinition ModelPath,
    BackendBooleanSettingDefinition PoseCorrection,
    List<BackendParameterGroupDefinition> Groups);

public sealed record BackendModelPathDefinition(
    string Key,
    string Label,
    string Description,
    string? DefaultValue);

public sealed record BackendBooleanSettingDefinition(
    string Key,
    string Label,
    string Description,
    bool DefaultValue);

public sealed record BackendParameterGroupDefinition(
    string Id,
    string Title,
    string Description,
    List<BackendParameterDefinition> Parameters);

public sealed record BackendParameterDefinition(
    string Key,
    string Label,
    string Unit,
    string Description,
    double DefaultValue,
    double Minimum,
    double Maximum,
    double Step,
    int DecimalPlaces);
