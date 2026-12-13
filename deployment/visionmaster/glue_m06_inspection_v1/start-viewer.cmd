@echo off
setlocal

set "VIEWER_ROOT=%~dp0..\..\vm-viewer"
if not exist "%VIEWER_ROOT%\start-viewer.cmd" (
    echo.
    echo Could not find the VM results viewer:
    echo %VIEWER_ROOT%\start-viewer.cmd
    echo.
    pause
    exit /b 1
)

call "%VIEWER_ROOT%\start-viewer.cmd"
exit /b %errorlevel%

endlocal
