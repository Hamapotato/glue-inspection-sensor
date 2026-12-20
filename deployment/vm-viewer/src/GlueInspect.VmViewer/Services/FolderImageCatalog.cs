using System.IO;

namespace GlueInspect.VmViewer.Services;

public sealed record FolderImageListing(
    string RequestedFolder,
    string EffectiveFolder,
    IReadOnlyList<string> ImagePaths);

/// <summary>
/// 扫描普通图像文件夹，或汇总三套合成路线样本中三档 frames 原图。
/// 普通目录不递归；只有明确的 route-set-* / clean|occasional|severe / frames
/// 结构才会跨目录聚合，避免把 masks 和 overlays 误当检测输入。
/// </summary>
public static class FolderImageCatalog
{
    private static readonly string[] SyntheticSampleTiers =
        ["clean", "occasional", "severe"];

    private static readonly HashSet<string> SupportedExtensions =
        new(StringComparer.OrdinalIgnoreCase)
        {
            ".bmp",
            ".png",
            ".jpg",
            ".jpeg",
            ".tif",
            ".tiff",
        };

    public static bool IsSupportedImage(string path) =>
        SupportedExtensions.Contains(Path.GetExtension(path));

    public static FolderImageListing Open(string folder)
    {
        if (string.IsNullOrWhiteSpace(folder))
            throw new ArgumentException("图像文件夹不能为空。", nameof(folder));

        var requested = Path.GetFullPath(folder);
        if (!Directory.Exists(requested))
            throw new DirectoryNotFoundException($"图像文件夹不存在：{requested}");

        var effective = requested;
        var paths = new List<string>();

        // 数据集根目录常带 preview_overview.png 等说明图。明确存在 frames
        // 子目录时，frames 才是唯一检测输入，不能让根目录预览抢先命中。
        var frames = Path.Combine(requested, "frames");
        if (Directory.Exists(frames))
        {
            var framePaths = EnumerateImages(frames);
            if (framePaths.Count > 0)
            {
                effective = frames;
                paths = framePaths;
            }
        }
        if (paths.Count == 0)
            paths = EnumerateImages(requested);
        if (paths.Count == 0)
        {
            var images = Path.Combine(requested, "images");
            if (Directory.Exists(images))
            {
                var imagePaths = EnumerateImages(images);
                if (imagePaths.Count > 0)
                {
                    effective = images;
                    paths = imagePaths;
                }
            }
        }
        if (paths.Count == 0)
        {
            var syntheticPaths = EnumerateSyntheticRouteSamples(requested);
            if (syntheticPaths.Count > 0)
                paths = syntheticPaths;
        }
        if (paths.Count == 0)
        {
            var routedPaths = EnumerateRoutedFrameDatasets(requested);
            if (routedPaths.Count > 0)
                paths = routedPaths;
        }

        return new FolderImageListing(requested, effective, paths);
    }

    private static List<string> EnumerateSyntheticRouteSamples(string folder)
    {
        var paths = new List<string>();
        var routeSets = Directory.EnumerateDirectories(
                folder,
                "route-set-*",
                SearchOption.TopDirectoryOnly)
            .OrderBy(path => Path.GetFileName(path), StringComparer.OrdinalIgnoreCase);
        foreach (var routeSet in routeSets)
        {
            foreach (var tier in SyntheticSampleTiers)
            {
                var frames = Path.Combine(routeSet, tier, "frames");
                if (Directory.Exists(frames))
                    paths.AddRange(EnumerateImages(frames));
            }
        }
        return paths;
    }

    private static List<string> EnumerateRoutedFrameDatasets(string folder)
    {
        var paths = new List<string>();
        foreach (var routeFolder in Directory.EnumerateDirectories(
                     folder,
                     "*",
                     SearchOption.TopDirectoryOnly)
                 .OrderBy(
                     path => Path.GetFileName(path),
                     StringComparer.OrdinalIgnoreCase))
        {
            var frames = Path.Combine(routeFolder, "frames");
            if (Directory.Exists(frames))
                paths.AddRange(EnumerateImages(frames));
        }
        return paths;
    }

    private static List<string> EnumerateImages(string folder) =>
        Directory.EnumerateFiles(folder, "*", SearchOption.TopDirectoryOnly)
            .Where(path => SupportedExtensions.Contains(Path.GetExtension(path)))
            .OrderBy(path => Path.GetFileName(path), StringComparer.OrdinalIgnoreCase)
            .ToList();
}
