#Requires -Version 5.1
<#
.SYNOPSIS
    РЈСЃС‚Р°РЅРѕРІС‰РёРє ant_detection РґР»СЏ Windows / ant_detection installer for Windows.

.DESCRIPTION
    Creates a virtual environment (.venv) in the repository root, installs
    PyTorch (CPU or CUDA build) and all project dependencies, then checks that
    the main packages can be imported.

.PARAMETER Cpu
    Install the CPU-only build of PyTorch (also used automatically when no
    NVIDIA graphics card is found).

.PARAMETER Cuda
    CUDA wheel to install: auto (default), cu118, cu121 or cu124.
    With "auto" the script reads the CUDA version supported by the installed
    NVIDIA driver and picks a matching build (cu118 for CUDA 11.x drivers).

.PARAMETER Recreate
    Delete the existing .venv and create a new one.

.PARAMETER NoBuild
    Do not build the standalone executable.  By default the installer also
    creates dist\AntBehaviorAnalyzer\AntBehaviorAnalyzer.exe, so the program can
    be used without Python on this or another computer.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File installers\install_windows.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File installers\install_windows.ps1 -Cpu
#>
[CmdletBinding()]
param(
    [switch]$Cpu,
    [ValidateSet("auto", "cu118", "cu121", "cu124")]
    [string]$Cuda = "auto",
    [switch]$Recreate,
    [switch]$NoBuild
)

$ErrorActionPreference = "Stop"

$Root        = Split-Path -Parent $PSScriptRoot
$Venv        = Join-Path $Root ".venv"
$PythonExe   = Join-Path $Venv "Scripts\python.exe"
$Requirements = Join-Path $PSScriptRoot "requirements-win.txt"

function Write-Step([string]$Text) { Write-Host "`n==> $Text" -ForegroundColor Cyan }
function Write-Ok([string]$Text)   { Write-Host "    $Text" -ForegroundColor Green }
function Fail([string]$Text)       { Write-Host "`nERROR: $Text" -ForegroundColor Red; exit 1 }

Write-Host "ant_detection installer (Windows)" -ForegroundColor White
Write-Host "Project: $Root"

# ---------------------------------------------------------------- Python ----
Write-Step "Looking for Python 3.10 - 3.12"

$PyPath = $null
$launcher = Get-Command py -ErrorAction SilentlyContinue
if ($launcher) {
    foreach ($version in @("3.12", "3.11", "3.10")) {
        try {
            $candidate = & py "-$version" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $candidate) {
                $PyPath = ($candidate | Select-Object -First 1).Trim()
                break
            }
        } catch { }
    }
}
if (-not $PyPath) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python) { $PyPath = $python.Source }
}
if (-not $PyPath) {
    Fail "Python was not found. Install Python 3.10-3.12 from https://www.python.org/downloads/windows/ and enable 'Add python.exe to PATH'."
}

$pyVersion = & $PyPath -c "import sys; print('%d.%d' % sys.version_info[:2])"
$pyMajor, $pyMinor = $pyVersion.Split(".")
if ([int]$pyMajor -ne 3 -or [int]$pyMinor -lt 10 -or [int]$pyMinor -gt 12) {
    Fail "Python $pyVersion found at $PyPath, but Python 3.10-3.12 is required."
}
Write-Ok "Using Python $pyVersion ($PyPath)"

# ------------------------------------------------------------------ venv ----
if ($Recreate -and (Test-Path $Venv)) {
    Write-Step "Removing the old virtual environment"
    Remove-Item $Venv -Recurse -Force
}

if (-not (Test-Path $PythonExe)) {
    Write-Step "Creating the virtual environment (.venv)"
    & $PyPath -m venv $Venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $PythonExe)) {
        Fail "Could not create the virtual environment. Try: $PyPath -m venv `"$Venv`""
    }
} else {
    Write-Ok "Existing virtual environment found: $Venv"
}

Write-Step "Updating pip, setuptools and wheel"
& $PythonExe -m pip install --upgrade pip setuptools wheel --quiet
if ($LASTEXITCODE -ne 0) { Fail "pip could not be updated. Check the internet connection." }

# ---------------------------------------------------------------- PyTorch ---
# The pair is pinned on purpose: torch 2.5.1 is the last release where
# torch.load() still defaults to weights_only=False.  ultralytics 8.2 (used by
# this project) relies on that default when it loads a .pt checkpoint; with
# torch >= 2.6 loading the models fails with "Weights only load failed".
$TorchVersion = "2.5.1"
$TorchvisionVersion = "0.20.1"

$hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$driverCuda = $null
if ($hasNvidia) {
    $smi = (& nvidia-smi 2>$null) -join "`n"
    $m = [regex]::Match($smi, 'CUDA Version:\s*([0-9]+)\.([0-9]+)')
    if ($m.Success) {
        $driverCuda = [version]("{0}.{1}" -f $m.Groups[1].Value, $m.Groups[2].Value)
    }
}

# Pick the CUDA build that the installed driver can actually run: a CUDA 12
# wheel does not work on a driver that supports only CUDA 11.
$cudaTag = ""
if (-not $Cpu) {
    if ($Cuda -ne "auto") {
        $cudaTag = $Cuda
    } elseif ($hasNvidia) {
        if ($driverCuda -eq $null) {
            $cudaTag = "cu121"
        } elseif ($driverCuda -ge [version]"12.4") {
            $cudaTag = "cu124"
        } elseif ($driverCuda -ge [version]"12.0") {
            $cudaTag = "cu121"
        } elseif ($driverCuda -ge [version]"11.0") {
            $cudaTag = "cu118"
        }
    }
}

if ($cudaTag) {
    $indexUrl = "https://download.pytorch.org/whl/$cudaTag"
    Write-Step "Installing PyTorch $TorchVersion with CUDA ($cudaTag) support"
    if ($driverCuda -ne $null -and $driverCuda -lt [version]"12.0") {
        Write-Host "    The NVIDIA driver supports CUDA $driverCuda, so the CUDA 11.8 build is used." -ForegroundColor Yellow
        Write-Host "    Update the driver (https://www.nvidia.com/drivers) to use a faster CUDA 12 build." -ForegroundColor Yellow
    }
} else {
    $indexUrl = "https://download.pytorch.org/whl/cpu"
    Write-Step "Installing PyTorch $TorchVersion (CPU build)"
    if ($hasNvidia -and -not $Cpu) {
        Write-Host "    The NVIDIA driver is too old for CUDA 11.8, the CPU build is used." -ForegroundColor Yellow
    }
}

function Install-PyTorchPackage {
    param(
        [string]$Package,
        [string]$IndexUrl,
        [int]$Attempts = 3,
        [switch]$CleanCache
    )
    for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
        $extra = @("--retries", "5", "--timeout", "120")
        if ($CleanCache) { $extra += "--no-cache-dir" }
        & $PythonExe -m pip install $Package --index-url $IndexUrl @extra
        if ($LASTEXITCODE -eq 0) { return $true }
        if ($attempt -lt $Attempts) {
            Write-Host "    attempt $attempt failed, retrying in 5 s..." -ForegroundColor Yellow
            Start-Sleep -Seconds 5
        }
    }
    return $false
}

# torch and torchvision are installed in two steps: if the index page of
# torchvision is temporarily unavailable, the 2.4 GB torch wheel is not
# downloaded again by every retry.
if (-not (Install-PyTorchPackage -Package "torch==$TorchVersion" -IndexUrl $indexUrl)) {
    Fail "PyTorch installation failed (index: $indexUrl). Check the internet connection or the proxy settings and run the installer again."
}
if (-not (Install-PyTorchPackage -Package "torchvision==$TorchvisionVersion" -IndexUrl $indexUrl -CleanCache)) {
    Fail @"
torch $TorchVersion is installed, but torchvision $TorchvisionVersion could not be downloaded from $indexUrl.

This is usually a temporary problem of download.pytorch.org (the index page of
torchvision returns no files for a while).  Try one of the following:
  * run the installer again in a minute;
  * run it with another CUDA index:  install_windows.bat -Cuda cu124
  * check that a proxy or antivirus does not block download.pytorch.org.
"@
}

# ----------------------------------------------------------- dependencies ---
Write-Step "Installing project dependencies (requirements-win.txt)"
& $PythonExe -m pip install -r $Requirements
if ($LASTEXITCODE -ne 0) { Fail "Dependency installation failed." }

# ---------------------------------------------------------------- check ----
Write-Step "Checking the installation"
$check = @'
import sys
modules = ["numpy", "cv2", "torch", "torchvision", "ultralytics", "PyQt5",
           "pandas", "yaml", "filterpy", "scipy", "shapely", "matplotlib"]
missing = []
for name in modules:
    try:
        __import__(name)
    except Exception as exc:
        missing.append(f"{name}: {exc}")
if missing:
    print("FAILED")
    print("\n".join(missing))
    sys.exit(1)
import torch
print(f"OK  python {sys.version.split()[0]}  torch {torch.__version__}  cuda available: {torch.cuda.is_available()}")
'@
$check | & $PythonExe -
if ($LASTEXITCODE -ne 0) { Fail "Some packages cannot be imported (see the list above)." }

if ($cudaTag) {
    $cudaState = & $PythonExe -c "import torch; print(1 if torch.cuda.is_available() else 0)"
    if ($cudaState.Trim() -ne "1") {
        Write-Host "`nWARNING: the CUDA build is installed, but the GPU is not available." -ForegroundColor Yellow
        Write-Host "The NVIDIA driver is probably older than CUDA $cudaTag."
        Write-Host "Update the driver from https://www.nvidia.com/drivers and run the installer again,"
        Write-Host "or use the CPU build: installers\install_windows.bat -Cpu"
    } else {
        Write-Ok "CUDA is available"
    }
}

# -------------------------------------------------------------------- exe ---
if ($NoBuild) {
    Write-Host "`nThe executable build was skipped (-NoBuild)." -ForegroundColor Yellow
} else {
    & $PythonExe -c "import PyInstaller" 2>$null
    if ($LASTEXITCODE -ne 0) { Fail "PyInstaller is not installed. Run the installer again without -NoBuild." }

    Write-Step "Building the standalone application (this takes 5-15 minutes)"
    Write-Host "    Source: gui\desktop.py"
    Write-Host "    Output: $Root\dist\AntBehaviorAnalyzer"

    $pyiArgs = @(
        "-m", "PyInstaller",
        "--noconfirm", "--clean", "--windowed",
        "--name", "AntBehaviorAnalyzer",
        "--icon", "gui\ant.ico",
        "--paths", ".",
        "--hidden-import", "matplotlib",
        "--hidden-import", "oyaml",
        "--hidden-import", "ruamel.yaml",
        "--collect-all", "ultralytics",
        "--add-data", "gui\antBehaviorAnalyzer.ui;.",
        "--add-data", "gui\DynamicDensityParam.ui;.",
        "--add-data", "gui\MeanSpeed.ui;.",
        "--add-data", "gui\TrafficIntensity.ui;.",
        "gui\desktop.py"
    )
    Push-Location $Root
    try {
        & $PythonExe @pyiArgs
        $buildExit = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($buildExit -ne 0) { Fail "PyInstaller failed. Read the message above." }

    $exePath = Join-Path $Root "dist\AntBehaviorAnalyzer\AntBehaviorAnalyzer.exe"
    if (-not (Test-Path $exePath)) { Fail "The build finished, but $exePath was not created." }

    if (Test-Path (Join-Path $Root "best_model")) {
        Write-Ok "Weights: $Root\best_model (the .exe finds this folder automatically)"
    } else {
        Write-Host "    Put the weights into $Root\best_model before starting the .exe."
    }

    # The build folder contains only temporary PyInstaller files; the runnable
    # application is in dist.  Keeping it looked like a second, broken program.
    $workDir = Join-Path $Root "build"
    if (Test-Path $workDir) { Remove-Item $workDir -Recurse -Force }
    Remove-Item (Join-Path $Root "AntBehaviorAnalyzer.spec") -Force -ErrorAction SilentlyContinue

    Write-Ok "Executable: $exePath"
}

Write-Host "`nInstallation completed successfully." -ForegroundColor Green
Write-Host @"

Next steps:
  1. Download the model weights and put them into: $Root\best_model
     (see docs\en\models.md for the folder layout and the links)
  2. Start the GUI:            installers\run_gui.bat
     or the built application: dist\AntBehaviorAnalyzer\AntBehaviorAnalyzer.exe
  3. Full instruction:         docs\en\install-windows.md

"@

