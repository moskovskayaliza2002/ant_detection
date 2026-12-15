@echo off
rem Double-click launcher for the Windows installer.
rem It creates .venv in the repository root and installs all dependencies.
rem Usage:  install_windows.bat [-Cpu] [-Cuda auto|cu118|cu121|cu124] [-Recreate] [-NoBuild]

setlocal
cd /d "%~dp0.."

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_windows.ps1" %*

if errorlevel 1 (
    echo.
    echo Installation failed. Read the message above.
    pause
    exit /b 1
)

echo.
echo Done. Press any key to close this window.
pause >nul
