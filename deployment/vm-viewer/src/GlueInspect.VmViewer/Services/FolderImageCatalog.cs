using System.IO;

namespace GlueInspect.VmViewer.Services;

public sealed record FolderImageListing(
    string RequestedFolder,
    string EffectiveFolder,
    IReadOnlyList<string> ImagePaths);

/// <summary>扫描文件夹中的可检测图像，不递归处理子目录。</summary>
public static class FolderImageCatalog
{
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
        var paths = EnumerateImages(effective);
        if (paths.Count == 0)
        {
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
        }

        return new FolderImageListing(requested, effective, paths);
    }

    private static List<string> EnumerateImages(string folder) =>
        Directory.EnumerateFiles(folder, "*", SearchOption.TopDirectoryOnly)
            .Where(path => SupportedExtensions.Contains(Path.GetExtension(path)))
            .OrderBy(path => Path.GetFileName(path), StringComparer.OrdinalIgnoreCase)
            .ToList();
}
