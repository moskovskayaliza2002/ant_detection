@echo off
rem Builds a standalone Windows application (PyInstaller) from gui\desktop.py.
rem Result: dist\AntBehaviorAnalyzer\AntBehaviorAnalyzer.exe
rem
rem Requirements: run installers\install_windows.bat once
rem               (PyInstaller is in requirements-win.txt).

setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo The virtual environment was not found.
    echo Run installers\install_windows.bat first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo PyInstaller is not installed.
    echo Run: installers\install_windows.bat
    pause
    exit /b 1
)

echo Building the application. This can take several minutes...
echo.

".venv\Scripts\python.exe" -m PyInstaller ^
    --noconfirm --clean --windowed ^
    --name AntBehaviorAnalyzer ^
    --icon "gui\ant.ico" ^
    --paths "." ^
    --hidden-import matplotlib ^
    --hidden-import oyaml ^
    --hidden-import ruamel.yaml ^
    --collect-all ultralytics ^
    --add-data "gui\antBehaviorAnalyzer.ui;." ^
    --add-data "gui\DynamicDensityParam.ui;." ^
    --add-data "gui\MeanSpeed.ui;." ^
    --add-data "gui\TrafficIntensity.ui;." ^
    "gui\desktop.py"

if errorlevel 1 (
    echo.
    echo Build failed. Read the message above.
    pause
    exit /b 1
)

if exist "best_model" (
    echo Weights: best_model (the .exe finds this folder automatically)
) else (
    echo best_model was not found: put the weights into best_model
)

rem Remove the temporary PyInstaller work directory: the runnable program is
rem only in dist, and the files in build look like a second broken application.
if exist "build" rmdir /S /Q "build"
if exist "AntBehaviorAnalyzer.spec" del /Q "AntBehaviorAnalyzer.spec"

echo.
echo Build completed: dist\AntBehaviorAnalyzer\AntBehaviorAnalyzer.exe
echo.
pause
