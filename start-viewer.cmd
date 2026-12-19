@echo off
setlocal

call "%~dp0deployment\vm-viewer\start-viewer.cmd"
exit /b %errorlevel%
