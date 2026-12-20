using System.IO;

namespace GlueInspect.VmViewer.Services;

/// <summary>工作台内置输入数据集预设。</summary>
public static class ViewerInputPresets
{
    public const string Bf2Id = "bf2";
    public const string SyntheticId = "synthetic-route-samples";
    public const string GeneratedTestSetId = "generated-route-test-occasional";

    public static string? ResolveBf2Folder(string? workspaceRoot) =>
        Resolve(
            workspaceRoot,
            "deployment",
            "visionmaster",
            "glue_bf2f491_inspection_v2",
            "dataset",
            "bf2-f491-real-v2-20261208",
            "images");

    public static string? ResolveSyntheticSamplesFolder(string? workspaceRoot) =>
        Resolve(
            workspaceRoot,
            "outputs",
            "synthetic",
            "glue-route-mask-360-v1");

    public static string? ResolveSyntheticMaskModel(string? workspaceRoot) =>
        Resolve(
            workspaceRoot,
            "outputs",
            "models",
            "route_mask",
            "route_mask_unet512_random80_seed20261220",
            "onnx",
            "mask.onnx");

    public static string? ResolveGeneratedTestSetFolder(
        string? workspaceRoot) =>
        Resolve(
            workspaceRoot,
            "outputs",
            "synthetic",
            "glue-route-sample-sets-v2",
            "route-set-01",
            "occasional");

    public static string? ResolveGeneratedTestSetTemplate(
        string? workspaceRoot) =>
        Resolve(
            workspaceRoot,
            "outputs",
            "synthetic",
            "glue-route-sample-sets-v2",
            "route-set-01",
            "template",
            "route_reference.png");

    /// <summary>
    /// 根据已加载目录识别当前预设；聚合目录仍以它的根目录作为 FolderPath。
    /// </summary>
    public static string? MatchId(string? workspaceRoot, string? folder)
    {
        if (string.IsNullOrWhiteSpace(folder))
            return null;
        var normalizedFolder = Normalize(folder);
        var bf2Folder = ResolveBf2Folder(workspaceRoot);
        if (bf2Folder is not null
            && string.Equals(
                normalizedFolder,
                bf2Folder,
                StringComparison.OrdinalIgnoreCase))
            return Bf2Id;

        var syntheticFolder = ResolveSyntheticSamplesFolder(workspaceRoot);
        if (syntheticFolder is not null
            && string.Equals(
                normalizedFolder,
                syntheticFolder,
                StringComparison.OrdinalIgnoreCase))
            return SyntheticId;

        var generatedFolder = ResolveGeneratedTestSetFolder(workspaceRoot);
        if (generatedFolder is null)
            return null;
        return string.Equals(
                   normalizedFolder,
                   generatedFolder,
                   StringComparison.OrdinalIgnoreCase)
               || string.Equals(
                   normalizedFolder,
                   Path.Combine(generatedFolder, "frames"),
                   StringComparison.OrdinalIgnoreCase)
            ? GeneratedTestSetId
            : null;
    }

    private static string? Resolve(
        string? workspaceRoot,
        params string[] relativeSegments)
    {
        if (string.IsNullOrWhiteSpace(workspaceRoot))
            return null;
        var path = Path.GetFullPath(workspaceRoot.Trim());
        foreach (var segment in relativeSegments)
            path = Path.Combine(path, segment);
        return Normalize(path);
    }

    private static string Normalize(string path) =>
        Path.GetFullPath(path.Trim())
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
}
