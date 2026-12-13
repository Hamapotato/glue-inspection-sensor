namespace GlueInspect.VmViewer.Controls;

/// <summary>参与双图视口同步的图片窗格。</summary>
public enum ImageViewPane
{
    Original,
    Caliper,
}

/// <summary>图片查看控件的缩放和平移状态。</summary>
public readonly record struct ImageViewport(
    double Scale,
    double OffsetX,
    double OffsetY)
{
    public static ImageViewport Identity => new(1, 0, 0);
}

/// <summary>
/// 管理原图与卡尺图的视口同步。
/// 程序应用视口时不回传事件，因此同步操作不会形成递归。
/// </summary>
public sealed class ImageViewportSynchronizer
{
    private readonly Action<ImageViewPane, ImageViewport> _applyViewport;
    private bool _hasViewport;

    public ImageViewportSynchronizer(
        bool isEnabled,
        Action<ImageViewPane, ImageViewport> applyViewport)
    {
        _applyViewport = applyViewport
            ?? throw new ArgumentNullException(nameof(applyViewport));
        IsEnabled = isEnabled;
    }

    public bool IsEnabled { get; private set; }

    public ImageViewPane MasterPane { get; private set; } = ImageViewPane.Original;

    public ImageViewport OriginalViewport { get; private set; } =
        ImageViewport.Identity;

    public ImageViewport CaliperViewport { get; private set; } =
        ImageViewport.Identity;

    /// <summary>记录一个窗格的新视口，并在同步开启时更新另一窗格。</summary>
    public void Report(ImageViewPane pane, ImageViewport viewport)
    {
        if (pane == ImageViewPane.Original)
            OriginalViewport = viewport;
        else
            CaliperViewport = viewport;

        MasterPane = pane;
        _hasViewport = true;
        if (IsEnabled)
            _applyViewport(OtherPane(pane), viewport);
    }

    /// <summary>切换同步开关；重新开启时以最后操作的窗格为准。</summary>
    public void SetEnabled(bool enabled)
    {
        if (IsEnabled == enabled)
            return;

        IsEnabled = enabled;
        if (enabled && _hasViewport)
            _applyViewport(OtherPane(MasterPane), ViewportFor(MasterPane));
    }

    private ImageViewport ViewportFor(ImageViewPane pane) =>
        pane == ImageViewPane.Original ? OriginalViewport : CaliperViewport;

    private static ImageViewPane OtherPane(ImageViewPane pane) =>
        pane == ImageViewPane.Original
            ? ImageViewPane.Caliper
            : ImageViewPane.Original;
}
