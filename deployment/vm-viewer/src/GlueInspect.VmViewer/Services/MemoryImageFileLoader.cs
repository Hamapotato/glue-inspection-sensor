using System.IO;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using GlueInspect.VmViewer.Models;

namespace GlueInspect.VmViewer.Services;

/// <summary>把本地 PNG/JPEG 等图像加载为前端统一使用的内存图像。</summary>
public static class MemoryImageFileLoader
{
    public static MemoryImage Load(string path)
    {
        using var stream = OpenShared(path);
        var decoder = BitmapDecoder.Create(
            stream,
            BitmapCreateOptions.PreservePixelFormat,
            BitmapCacheOption.OnLoad);
        var frame = decoder.Frames[0];
        if (frame.Format == PixelFormats.Gray8)
        {
            var stride = frame.PixelWidth;
            var pixels = new byte[checked(stride * frame.PixelHeight)];
            frame.CopyPixels(pixels, stride, 0);
            return new MemoryImage(
                frame.PixelWidth,
                frame.PixelHeight,
                stride,
                1,
                pixels);
        }

        BitmapSource rgb = frame.Format == PixelFormats.Rgb24
            ? frame
            : new FormatConvertedBitmap(frame, PixelFormats.Rgb24, null, 0);
        var rgbStride = checked(rgb.PixelWidth * 3);
        var rgbPixels = new byte[checked(rgbStride * rgb.PixelHeight)];
        rgb.CopyPixels(rgbPixels, rgbStride, 0);
        return new MemoryImage(
            rgb.PixelWidth,
            rgb.PixelHeight,
            rgbStride,
            2,
            rgbPixels);
    }

    public static BitmapSource? TryLoadThumbnail(string path, int width)
    {
        try
        {
            using var stream = OpenShared(path);
            var bitmap = new BitmapImage();
            bitmap.BeginInit();
            bitmap.CacheOption = BitmapCacheOption.OnLoad;
            bitmap.DecodePixelWidth = Math.Max(1, width);
            bitmap.StreamSource = stream;
            bitmap.EndInit();
            bitmap.Freeze();
            return bitmap;
        }
        catch (Exception ex) when (
            ex is IOException
                or UnauthorizedAccessException
                or NotSupportedException
                or InvalidOperationException)
        {
            return null;
        }
    }

    private static FileStream OpenShared(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException("图像文件不存在。", path);
        return new FileStream(
            path,
            FileMode.Open,
            FileAccess.Read,
            FileShare.ReadWrite | FileShare.Delete);
    }
}
