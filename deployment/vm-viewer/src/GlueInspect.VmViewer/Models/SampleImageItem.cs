using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace GlueInspect.VmViewer.Models;

/// <summary>文件夹图像输入列表中的一张待检测图像。</summary>
public sealed class SampleImageItem : INotifyPropertyChanged
{
    private string _verdict = "";
    private string _resultText = "待检测";

    public required string FullPath { get; init; }
    public required string FileName { get; init; }
    public required int Order { get; init; }
    public BitmapSource? Thumbnail { get; init; }

    public string OrderText => $"{Order:000}";

    public string Verdict
    {
        get => _verdict;
        private set
        {
            if (string.Equals(_verdict, value, StringComparison.Ordinal))
                return;
            _verdict = value;
            OnPropertyChanged();
        }
    }

    public string ResultText
    {
        get => _resultText;
        private set
        {
            if (string.Equals(_resultText, value, StringComparison.Ordinal))
                return;
            _resultText = value;
            OnPropertyChanged();
        }
    }

    public event PropertyChangedEventHandler? PropertyChanged;

    public void SetWaiting()
    {
        Verdict = "";
        ResultText = "检测中";
    }

    public void SetResult(string verdict, string verdictCode)
    {
        Verdict = verdict;
        ResultText = string.IsNullOrWhiteSpace(verdictCode)
            ? verdict
            : $"{verdict} · {verdictCode}";
    }

    public void SetError()
    {
        Verdict = "ERROR";
        ResultText = "输入失败";
    }

    private void OnPropertyChanged([CallerMemberName] string? propertyName = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
}
