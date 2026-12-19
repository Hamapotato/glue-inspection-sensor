using System.Windows;
using GlueInspect.VmViewer.Controls;
using GlueInspect.VmViewer.ViewModels;

namespace GlueInspect.VmViewer;

public partial class MainWindow : Window
{
    private readonly ImageViewportSynchronizer _viewportSynchronizer;

    public MainWindow()
    {
        InitializeComponent();
        _viewportSynchronizer = new ImageViewportSynchronizer(
            SyncViewToggle.IsChecked == true,
            ApplyViewport);
        OriginalViewer.ViewportChanged += (_, e) =>
            _viewportSynchronizer.Report(ImageViewPane.Original, e.Viewport);
        CaliperViewer.ViewportChanged += (_, e) =>
            _viewportSynchronizer.Report(ImageViewPane.Caliper, e.Viewport);
        SyncViewToggle.Checked += (_, _) => _viewportSynchronizer.SetEnabled(true);
        SyncViewToggle.Unchecked += (_, _) => _viewportSynchronizer.SetEnabled(false);
    }

    private void FitOriginal_Click(object sender, RoutedEventArgs e) => OriginalViewer.Fit();

    private void FitCaliper_Click(object sender, RoutedEventArgs e) => CaliperViewer.Fit();

    private void FitRouteMap_Click(object sender, RoutedEventArgs e) => RouteMapViewer.Fit();

    private void ApplyViewport(ImageViewPane pane, ImageViewport viewport)
    {
        if (pane == ImageViewPane.Original)
            OriginalViewer.ApplyViewport(viewport);
        else
            CaliperViewer.ApplyViewport(viewport);
    }
}
