using System.Diagnostics.CodeAnalysis;
using System.IO;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using GlueInspect.VmViewer.ViewModels;

namespace GlueInspect.VmViewer;

/// <summary>VM 结果查看器启动入口。只负责显示 VM 输出，不包含检测算法。</summary>
[SuppressMessage(
    "Design",
    "CA1001:Types that own disposable fields should be disposable",
    Justification = "WPF Application owns the view model for the process lifetime and disposes it in OnExit.")]
public partial class App : Application
{
    private MemoryMainViewModel? _viewModel;

    protected override async void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        var options = ViewerOptions.Parse(e.Args);
        _viewModel = new MemoryMainViewModel(options);
        var window = new MainWindow { DataContext = _viewModel };

        await _viewModel.StartAsync();
        var initialInputFolder = options.ResolveInitialInputFolder();
        if (!string.IsNullOrWhiteSpace(initialInputFolder)
            && (!string.IsNullOrWhiteSpace(options.InitialInputFolder)
                || _viewModel.Controller.Images.Count == 0))
            await _viewModel.Controller.LoadFolderAsync(initialInputFolder);
        if (string.Equals(
                options.InitialPanel,
                "camera",
                StringComparison.OrdinalIgnoreCase))
        {
            _viewModel.Controller.ShowCameraPanelCommand.Execute(null);
        }
        else if (string.Equals(
                     options.InitialPanel,
                     "backend-settings",
                     StringComparison.OrdinalIgnoreCase))
        {
            _viewModel.BackendSettings.OpenCommand.Execute(null);
        }

        if (options.ScreenshotPath is null)
        {
            window.Show();
            return;
        }

        window.WindowStartupLocation = WindowStartupLocation.Manual;
        window.Left = -30000;
        window.Top = 0;
        window.Width = 1880;
        window.Height = 1000;
        window.Show();
        if (options.PreviewVerdict is { } verdicts)
        {
            foreach (var verdict in verdicts.Split(
                         ',',
                         StringSplitOptions.RemoveEmptyEntries
                         | StringSplitOptions.TrimEntries))
            {
                _viewModel.ApplyResult(verdict);
            }
        }
        await Dispatcher.InvokeAsync(() => { }, DispatcherPriority.ApplicationIdle);
        await Task.Delay(options.ScreenshotDelayMs);
        SaveScreenshot(window, options.ScreenshotPath);
        _viewModel.Dispose();
        Shutdown();
    }

    private static void SaveScreenshot(Window window, string path)
    {
        var content = (FrameworkElement)window.Content;
        var dpi = VisualTreeHelper.GetDpi(content);
        var width = Math.Max(1, (int)(content.ActualWidth * dpi.DpiScaleX));
        var height = Math.Max(1, (int)(content.ActualHeight * dpi.DpiScaleY));
        var bitmap = new RenderTargetBitmap(width, height, 96 * dpi.DpiScaleX, 96 * dpi.DpiScaleY, PixelFormats.Pbgra32);
        var background = new DrawingVisual();
        using (var dc = background.RenderOpen())
            dc.DrawRectangle(new SolidColorBrush(Color.FromRgb(0x0B, 0x0F, 0x14)), null, new Rect(0, 0, content.ActualWidth, content.ActualHeight));
        bitmap.Render(background);
        bitmap.Render(content);
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(bitmap));
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var stream = File.Create(path);
        encoder.Save(stream);
    }

    protected override void OnExit(ExitEventArgs e)
    {
        _viewModel?.Dispose();
        base.OnExit(e);
    }
}

/// <summary>
/// 命令行设置。默认工作台使用本地文件夹和自研后端，不启动 TCP 监听；
/// Host/Port/PreferListen 仅为旧协议兼容与冒烟测试保留。
/// </summary>
public sealed record ViewerOptions
{
    public string ImagesFolder { get; init; } = @"D:\GlueVM\results";
    public string HistoryFolder { get; init; } = @"D:\GlueVM\history";
    public string Host { get; init; } = "127.0.0.1";
    public int Port { get; init; } = 5001;
    public bool PreferListen { get; init; } = true;
    public int MatchWindowMs { get; init; } = 2000;
    public string? ScreenshotPath { get; init; }
    public string? PreviewVerdict { get; init; }
    public int ScreenshotDelayMs { get; init; } = 500;
    public string ControllerOutputFolder { get; init; } =
        @"D:\GlueVM\controller";
    public string? WorkspaceRoot { get; init; } =
        Services.WorkspaceLocator.Find();
    public string? InitialInputFolder { get; init; }
    public string PythonExecutable { get; init; } = "py";
    public string[] PythonPrefixArguments { get; init; } = ["-3"];
    public string? InitialPanel { get; init; }
    public int CameraDevice { get; init; }
    public double CameraFramesPerSecond { get; init; } = 10.0;
    public int CameraLineSampleMilliseconds { get; init; } = 20;
    public double? CameraExposureMicroseconds { get; init; }
    public double? CameraGainDb { get; init; }
    public string? CameraSdkPath { get; init; }

    public static ViewerOptions Parse(string[] args)
    {
        var map = new Dictionary<string, string?>(StringComparer.OrdinalIgnoreCase);
        for (var i = 0; i < args.Length; i++)
        {
            if (!args[i].StartsWith("--", StringComparison.Ordinal))
                continue;
            map[args[i][2..]] = i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal)
                ? args[++i]
                : null;
        }

        var port = 5001;
        if (map.TryGetValue("port", out var portText) && int.TryParse(portText, out var parsedPort))
            port = parsedPort;
        var screenshotDelay = 500;
        if (map.TryGetValue("screenshot-delay-ms", out var delayText) && int.TryParse(delayText, out var parsedDelay))
            screenshotDelay = Math.Clamp(parsedDelay, 200, 30000);
        var matchWindow = 2000;
        if (map.TryGetValue("match-window-ms", out var matchText) && int.TryParse(matchText, out var parsedMatchWindow))
            matchWindow = Math.Clamp(parsedMatchWindow, 100, 30000);
        var cameraDevice = 0;
        if (map.TryGetValue("camera-device", out var deviceText)
            && int.TryParse(deviceText, out var parsedDevice))
        {
            cameraDevice = Math.Max(0, parsedDevice);
        }
        var cameraFps = 10.0;
        if (map.TryGetValue("camera-fps", out var fpsText)
            && double.TryParse(
                fpsText,
                System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture,
                out var parsedFps)
            && parsedFps > 0)
        {
            cameraFps = Math.Clamp(parsedFps, 0.1, 500.0);
        }
        var cameraLineSampleMs = 20;
        if (map.TryGetValue("camera-line-sample-ms", out var lineSampleText)
            && int.TryParse(lineSampleText, out var parsedLineSampleMs))
        {
            cameraLineSampleMs = Math.Clamp(parsedLineSampleMs, 5, 1000);
        }
        double? cameraExposure = null;
        if (map.TryGetValue("camera-exposure-us", out var exposureText)
            && double.TryParse(
                exposureText,
                System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture,
                out var parsedExposure))
        {
            cameraExposure = Math.Max(0.0, parsedExposure);
        }
        double? cameraGain = null;
        if (map.TryGetValue("camera-gain-db", out var gainText)
            && double.TryParse(
                gainText,
                System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture,
                out var parsedGain))
        {
            cameraGain = parsedGain;
        }

        return new ViewerOptions
        {
            ImagesFolder = map.GetValueOrDefault("images") ?? @"D:\GlueVM\results",
            HistoryFolder = map.GetValueOrDefault("history") ?? @"D:\GlueVM\history",
            Host = map.GetValueOrDefault("host") ?? "127.0.0.1",
            Port = port,
            PreferListen = !map.ContainsKey("tcp-client"),
            MatchWindowMs = matchWindow,
            ScreenshotPath = map.GetValueOrDefault("screenshot"),
            PreviewVerdict = map.GetValueOrDefault("verdict"),
            ScreenshotDelayMs = screenshotDelay,
            ControllerOutputFolder = map.GetValueOrDefault("controller-output")
                ?? @"D:\GlueVM\controller",
            WorkspaceRoot = map.GetValueOrDefault("workspace")
                ?? Services.WorkspaceLocator.Find(),
            InitialInputFolder = map.GetValueOrDefault("input-folder"),
            PythonExecutable = map.GetValueOrDefault("python") ?? "py",
            InitialPanel = map.GetValueOrDefault("initial-panel"),
            CameraDevice = cameraDevice,
            CameraFramesPerSecond = cameraFps,
            CameraLineSampleMilliseconds = cameraLineSampleMs,
            CameraExposureMicroseconds = cameraExposure,
            CameraGainDb = cameraGain,
            CameraSdkPath = map.GetValueOrDefault("camera-sdk"),
        };
    }

    /// <summary>
    /// 当前工作台默认打开仓库内 BF2 原始 JPG 目录；显式
    /// --input-folder 仍优先。默认目录不存在时不伪造输入。
    /// </summary>
    public string? ResolveInitialInputFolder()
    {
        if (!string.IsNullOrWhiteSpace(InitialInputFolder))
            return InitialInputFolder;
        var workspace = WorkspaceRoot;
        if (string.IsNullOrWhiteSpace(workspace))
            return null;
        var candidate = Path.GetFullPath(Path.Combine(
            workspace,
            "deployment",
            "visionmaster",
            "glue_bf2f491_inspection_v2",
            "dataset",
            "bf2-f491-real-v2-20261208",
            "images"));
        return Directory.Exists(candidate) ? candidate : null;
    }
}
