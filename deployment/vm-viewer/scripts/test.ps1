param(
    [string]$Dotnet = "dotnet"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$project = Join-Path $root "tests\GlueInspect.VmViewer.SmokeTests\GlueInspect.VmViewer.SmokeTests.csproj"

& $Dotnet build $project -c Release
if ($LASTEXITCODE -ne 0) {
    throw "Viewer build failed with exit code $LASTEXITCODE"
}

& $Dotnet run --project $project -c Release --no-build
if ($LASTEXITCODE -ne 0) {
    throw "Viewer smoke tests failed with exit code $LASTEXITCODE"
}

# 真正启动一次 WPF 窗口并截图，覆盖仅编译无法发现的运行时绑定错误。
$viewerProject = Join-Path $root "src\GlueInspect.VmViewer\GlueInspect.VmViewer.csproj"
$viewerBin = Join-Path $root "src\GlueInspect.VmViewer\bin\Release\net10.0-windows"
$viewerDll = Join-Path $viewerBin "GlueInspect.VmViewer.dll"
$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) (
    "GlueInspect.VmViewer.UiTest-" + [Guid]::NewGuid().ToString("N"))
$screenshot = Join-Path $tempRoot "dashboard.png"
$settingsScreenshot = Join-Path $tempRoot "backend-settings.png"
$history = Join-Path $tempRoot "history"
$process = $null

New-Item -ItemType Directory -Path $tempRoot | Out-Null
try {
    & $Dotnet build $viewerProject -c Release
    if ($LASTEXITCODE -ne 0) {
        throw "Viewer window build failed with exit code $LASTEXITCODE"
    }

    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $Dotnet
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
    foreach ($argument in @(
        $viewerDll,
        "--screenshot", $screenshot,
        "--history", $history,
        "--verdict", "OK,OK,NG,OK,NG,NG,OK,OK,OK,NG",
        "--screenshot-delay-ms", "400"
    )) {
        $startInfo.ArgumentList.Add($argument)
    }

    $process = [System.Diagnostics.Process]::Start($startInfo)
    if (-not $process.WaitForExit(15000)) {
        $process.Kill($true)
        throw "Viewer window screenshot timed out"
    }
    if ($process.ExitCode -ne 0) {
        throw "Viewer window failed with exit code $($process.ExitCode)"
    }
    $screenshotFile = Get-Item -LiteralPath $screenshot -ErrorAction SilentlyContinue
    if ($null -eq $screenshotFile -or $screenshotFile.Length -lt 10000) {
        throw "Viewer window screenshot was not created correctly"
    }

    $settingsStartInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $settingsStartInfo.FileName = $Dotnet
    $settingsStartInfo.UseShellExecute = $false
    $settingsStartInfo.CreateNoWindow = $true
    $settingsStartInfo.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
    foreach ($argument in @(
        $viewerDll,
        "--screenshot", $settingsScreenshot,
        "--history", $history,
        "--initial-panel", "backend-settings",
        "--screenshot-delay-ms", "800"
    )) {
        $settingsStartInfo.ArgumentList.Add($argument)
    }

    $process = [System.Diagnostics.Process]::Start($settingsStartInfo)
    if (-not $process.WaitForExit(15000)) {
        $process.Kill($true)
        throw "Backend settings page screenshot timed out"
    }
    if ($process.ExitCode -ne 0) {
        throw "Backend settings page failed with exit code $($process.ExitCode)"
    }
    $settingsScreenshotFile = Get-Item `
        -LiteralPath $settingsScreenshot `
        -ErrorAction SilentlyContinue
    if ($null -eq $settingsScreenshotFile -or $settingsScreenshotFile.Length -lt 10000) {
        throw "Backend settings page screenshot was not created correctly"
    }
}
finally {
    if ($null -ne $process -and -not $process.HasExited) {
        $process.Kill($true)
    }
    if (Test-Path -LiteralPath $tempRoot) {
        $resolvedTempRoot = [System.IO.Path]::GetFullPath($tempRoot)
        $tempBase = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath())
        if (-not $resolvedTempRoot.StartsWith(
            $tempBase,
            [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to clean a test directory outside the system temp path"
        }
        Remove-Item -LiteralPath $resolvedTempRoot -Recurse -Force
    }
}
