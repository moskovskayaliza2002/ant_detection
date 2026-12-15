@echo off
rem Starts the desktop application from the project virtual environment.
rem The GUI itself is in gui\desktop.py; this file only activates .venv.

setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo The virtual environment was not found.
    echo Run installers\install_windows.bat first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" "gui\desktop.py"
if errorlevel 1 (
    echo.
    echo The application exited with an error. Read the message above.
    pause
)
