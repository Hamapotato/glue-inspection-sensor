using System.Collections;
using System.Collections.Specialized;
using System.Globalization;
using System.Windows;
using System.Windows.Media;
using GlueInspect.VmViewer.Models;

namespace GlueInspect.VmViewer.Controls;

/// <summary>
/// 绘制最近 10 秒的 LineStatus 数字阶梯波形；图中只有 HIGH/LOW，不表示模拟电压。
/// </summary>
public sealed class DigitalWaveformControl : FrameworkElement
{
    private const long VisibleWindowMs = 10_000;
    private static readonly Brush BackgroundBrush =
        new SolidColorBrush(Color.FromRgb(0x09, 0x0E, 0x14));
    private static readonly Brush GridBrush =
        new SolidColorBrush(Color.FromRgb(0x27, 0x33, 0x40));
    private static readonly Brush HighBrush =
        new SolidColorBrush(Color.FromRgb(0x75, 0xDD, 0xF7));
    private static readonly Brush LowBrush =
        new SolidColorBrush(Color.FromRgb(0x8A, 0x9A, 0xAD));
    private static readonly Brush EdgeBrush =
        new SolidColorBrush(Color.FromRgb(0xF4, 0xB7, 0x42));
    private static readonly Brush LabelBrush =
        new SolidColorBrush(Color.FromRgb(0xA8, 0xB3, 0xC1));
    private static readonly Pen GridPen = new(GridBrush, 1);
    private static readonly Pen HighPen = new(HighBrush, 2);
    private static readonly Pen LowPen = new(LowBrush, 2);
    private static readonly Pen EdgePen = new(EdgeBrush, 1.5);
    private INotifyCollectionChanged? _observed;

    public static readonly DependencyProperty SamplesProperty =
        DependencyProperty.Register(
            nameof(Samples),
            typeof(IEnumerable),
            typeof(DigitalWaveformControl),
            new FrameworkPropertyMetadata(
                null,
                FrameworkPropertyMetadataOptions.AffectsRender,
                OnSamplesChanged));

    public IEnumerable? Samples
    {
        get => (IEnumerable?)GetValue(SamplesProperty);
        set => SetValue(SamplesProperty, value);
    }

    protected override void OnRender(DrawingContext drawingContext)
    {
        var bounds = new Rect(0, 0, ActualWidth, ActualHeight);
        drawingContext.DrawRoundedRectangle(
            BackgroundBrush,
            new Pen(GridBrush, 1),
            bounds,
            5,
            5);
        if (ActualWidth < 120 || ActualHeight < 80)
            return;

        var plot = new Rect(
            42,
            12,
            Math.Max(1, ActualWidth - 54),
            Math.Max(1, ActualHeight - 38));
        for (var index = 0; index <= 10; index++)
        {
            var x = plot.Left + plot.Width * index / 10;
            drawingContext.DrawLine(
                GridPen,
                new Point(x, plot.Top),
                new Point(x, plot.Bottom));
        }
        drawingContext.DrawLine(
            GridPen,
            new Point(plot.Left, plot.Top + plot.Height / 2),
            new Point(plot.Right, plot.Top + plot.Height / 2));

        var highY = plot.Top + 16;
        var lowY = plot.Bottom - 18;
        DrawLabel(drawingContext, "HIGH", 4, highY - 7);
        DrawLabel(drawingContext, "LOW", 4, lowY - 7);
        DrawLabel(drawingContext, "-10 s", plot.Left, plot.Bottom + 5);
        DrawLabel(drawingContext, "-5 s", plot.Left + plot.Width / 2 - 9, plot.Bottom + 5);
        DrawLabel(drawingContext, "现在", plot.Right - 20, plot.Bottom + 5);

        var samples = Samples?
            .OfType<DigitalLineSample>()
            .OrderBy(sample => sample.TimestampUnixMs)
            .ToArray() ?? [];
        if (samples.Length == 0)
        {
            DrawLabel(
                drawingContext,
                "等待 LineStatus 样本",
                plot.Left + 12,
                plot.Top + plot.Height / 2 - 7);
            return;
        }

        var latestTimestamp = samples[^1].TimestampUnixMs;
        var windowStart = latestTimestamp - VisibleWindowMs;
        var previousBeforeWindow = samples.LastOrDefault(
            sample => sample.TimestampUnixMs < windowStart);
        var visible = samples
            .Where(sample => sample.TimestampUnixMs >= windowStart)
            .ToArray();
        if (visible.Length == 0)
            visible = [samples[^1]];

        var state = previousBeforeWindow?.IsHigh ?? visible[0].IsHigh;
        var lastX = plot.Left;
        foreach (var sample in visible)
        {
            var x = (float)(
                plot.Left
                + (sample.TimestampUnixMs - windowStart)
                * plot.Width
                / VisibleWindowMs);
            x = Math.Clamp(x, (float)plot.Left, (float)plot.Right);
            var previousY = state ? highY : lowY;
            if (x > lastX)
            {
                drawingContext.DrawLine(
                    state ? HighPen : LowPen,
                    new Point(lastX, previousY),
                    new Point(x, previousY));
            }
            if (sample.IsHigh != state)
            {
                var newY = sample.IsHigh ? highY : lowY;
                drawingContext.DrawLine(
                    EdgePen,
                    new Point(x, previousY),
                    new Point(x, newY));
                state = sample.IsHigh;
            }
            lastX = x;
        }
        drawingContext.DrawLine(
            state ? HighPen : LowPen,
            new Point(lastX, state ? highY : lowY),
            new Point(plot.Right, state ? highY : lowY));
    }

    private static void OnSamplesChanged(
        DependencyObject dependencyObject,
        DependencyPropertyChangedEventArgs args)
    {
        var control = (DigitalWaveformControl)dependencyObject;
        if (control._observed is not null)
            control._observed.CollectionChanged -= control.OnCollectionChanged;
        control._observed = args.NewValue as INotifyCollectionChanged;
        if (control._observed is not null)
            control._observed.CollectionChanged += control.OnCollectionChanged;
        control.InvalidateVisual();
    }

    private void OnCollectionChanged(
        object? sender,
        NotifyCollectionChangedEventArgs args) =>
        InvalidateVisual();

    private void DrawLabel(
        DrawingContext drawingContext,
        string text,
        double x,
        double y)
    {
        var formatted = new FormattedText(
            text,
            CultureInfo.InvariantCulture,
            FlowDirection.LeftToRight,
            new Typeface("Segoe UI"),
            10,
            LabelBrush,
            VisualTreeHelper.GetDpi(this).PixelsPerDip);
        drawingContext.DrawText(formatted, new Point(x, y));
    }
}
