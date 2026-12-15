# Installation on Windows

[**English**](install-windows.md) | [Русский](../ru/install-windows.md)

This page describes a clean installation of **ant_detection** on Windows 10/11 (x64).
The whole procedure takes 15–40 minutes, most of it is downloading PyTorch.

> If you only want to use the program, you do not need to compile anything:
> the installer creates a virtual environment and installs the ready-made packages.

## Table of contents

* [1. What you need](#1-what-you-need)
* [2. Install Python](#2-install-python)
* [3. Download the project](#3-download-the-project)
* [4. Run the installer](#4-run-the-installer)
* [5. Download the model weights](#5-download-the-model-weights)
* [6. Launch the application](#6-launch-the-application)
* [7. Optional: build a standalone .exe](#7-optional-build-a-standalone-exe)
* [8. Manual installation](#8-manual-installation)
* [9. Troubleshooting](#9-troubleshooting)

## 1. What you need

| Component | Requirement |
| --- | --- |
| OS | Windows 10 or 11, 64-bit |
| Python | 3.10, 3.11 or 3.12 (64-bit) |
| Disk space | ~5 GB (virtual environment + PyTorch), plus space for videos and results |
| RAM | 8 GB minimum, 16 GB recommended |
| GPU | optional, NVIDIA with a recent driver; otherwise the CPU is used |
| Internet | required for installation and for the first download of the weights |

> **CUDA and the driver.** A CUDA 12 wheel needs a driver that supports CUDA 12
> (the version is shown by `nvidia-smi` in the top-right corner). The installer
> reads this value and chooses `cu118` for CUDA 11.x drivers, `cu121` for
> CUDA 12.0–12.3 and `cu124` for 12.4+. A newer driver is always backward
> compatible, so updating it is the best way to get the fastest build.

The path to the project should be short and contain only Latin letters and digits,
for example `C:\ant_detection`. Spaces and Cyrillic characters in the path may break
some libraries (OpenCV, PyInstaller).

## 2. Install Python

1. Open <https://www.python.org/downloads/windows/> and download the latest
   **Python 3.12** installer (64-bit).
2. Start the installer and **enable the checkbox “Add python.exe to PATH”**
   on the first screen.
3. Choose “Install Now” and wait for the end.
4. Check the installation — open “Command Prompt” (Win + R → `cmd`) and run:

   ```bat
   py --version
   ```

   You should see something like `Python 3.12.x`.

## 3. Download the project

Option A — without Git:

1. Open the repository page on GitHub.
2. Press **Code → Download ZIP**.
3. Extract the archive, for example to `C:\ant_detection`.
   Make sure that `C:\ant_detection\README.md` exists after extraction.

Option B — with Git:

```bat
git clone <repository-url> C:\ant_detection
```

## 4. Run the installer

Open the folder `C:\ant_detection\installers` and double-click **`install_windows.bat`**.

The installer will:

1. find Python 3.10–3.12;
2. create the virtual environment `C:\ant_detection\.venv`;
3. update `pip`, `setuptools` and `wheel`;
4. install PyTorch: the CUDA build if an NVIDIA card is found, otherwise the CPU build;
5. install everything from [`requirements-win.txt`](../../installers/requirements-win.txt);
6. check that the main packages can be imported and print a summary.

> **Versions of PyTorch.** The installer pins **torch 2.5.1 + torchvision 0.20.1**.
> This is not an accident: starting with torch 2.6, `torch.load()` defaults to
> `weights_only=True`, and the YOLO library version used here (ultralytics 8.2)
> cannot load `.pt` checkpoints with that default. If you install a newer torch
> manually, loading the YOLO weights will fail with `Weights only load failed`.

At the end you should see:

```
OK  python 3.12.x  torch 2.4.x  cuda available: True/False
Installation completed successfully.
```

### Installer options

| Command | What it does |
| --- | --- |
| `install_windows.bat` | Default: a CUDA build matching the driver; `nvidia-smi` is used to detect the supported CUDA version. CPU build when there is no NVIDIA card |
| `install_windows.bat -Cpu` | Force the CPU build (smaller download, slower detection) |
| `install_windows.bat -Cuda cu118` | Force a CUDA wheel: `cu118`, `cu121` or `cu124` |
| `install_windows.bat -NoBuild` | Install only the Python environment, do not build the .exe |
| `install_windows.bat -Recreate` | Delete the old `.venv` and install from scratch |

The installer can be re-run at any time: it reuses the existing `.venv` and only
installs what is missing.

## 5. Download the model weights

The program does not include the trained weights (they are too large for a git
repository). The list of models and the download links are on the page
[**Models**](models.md).

Put the files into `C:\ant_detection\best_model` exactly like this:

```
best_model/
├── polygon_yolo/
│   └── weights/
│       └── best.pt          # yolo8m_polygon
├── natural_sub_yolo/
│   └── weights/
│       └── best.pt          # yolo8m_polygon_sand_birch
└── resnet_best.pth          # keypoint R-CNN ResNet-50
```

If the files are in place, the GUI fills the path to the model automatically
(menu **Model → Yolo / ResNet** and **Type of background → Polygon / Natural**).

## 6. Launch the application

Double-click **`C:\ant_detection\installers\run_gui.bat`**.

The first start takes 10–30 seconds (PyTorch and the model are loaded into memory).
The main window is described in the [GUI guide](gui.md).

You can create a shortcut on the desktop: right-click `run_gui.bat` →
**Send to → Desktop (create shortcut)**.

## 7. Standalone .exe

The installer **always builds the standalone application** at the end, so after
`install_windows.bat` you have both options:

* `installers\run_gui.bat` — start from the source code (fast);
* `dist\AntBehaviorAnalyzer\AntBehaviorAnalyzer.exe` — the standalone build that
  does not need Python on the target computer.

The build takes 5–15 minutes and needs several gigabytes of disk space, because
PyTorch is bundled inside.

The executable looks for `best_model` in this order: next to the `.exe`, then
in its parent folders (so `D:\ant_detection\ant_detection\best_model` is found
from `dist\AntBehaviorAnalyzer`), and finally in the current working directory.
The weights therefore live **only in the project root** — there is no copy inside
`dist`. If you move the program to another computer, put `best_model` next to the
`.exe`.

The `_internal` folder must stay next to the `.exe` — copy the whole
`dist\AntBehaviorAnalyzer` folder if you move the program to another computer.

> The `build/` folder is a temporary PyInstaller work directory; the installer
> deletes it after a successful build. The program to run is only
> `dist\AntBehaviorAnalyzer\AntBehaviorAnalyzer.exe`.

To rebuild the executable later (for example after changing the code):

```bat
installers\build_exe_windows.bat
```

To install only the Python environment without building, run
`install_windows.bat -NoBuild`. Build on the same Windows and Python version that
the end users will have. Antivirus software sometimes blocks PyInstaller — add the
project folder to the exclusions if the build fails at the packing step.

## 8. Manual installation

If you prefer to run the commands yourself (for example, inside PyCharm or VS Code):

```bat
cd C:\ant_detection
py -3.12 -m venv .venv
.venv\Scripts\activate.bat

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r installers\requirements-win.txt

python gui\desktop.py
```

Replace `cu121` with `cpu`, `cu118` or `cu124` if you need another build of PyTorch.
The installer does exactly the same, so both methods produce identical environments.

## 9. Troubleshooting

| Problem | Solution |
| --- | --- |
| `Python was not found` | Reinstall Python with “Add python.exe to PATH”, or run `py -3.12 --version` manually |
| `No module named venv` | The Python installation is incomplete; reinstall Python with the default options |
| PyTorch download is very slow | Use the CPU build: `install_windows.bat -Cpu`, or install a CUDA build that matches your driver |
| `CUDA out of memory` | Close other GPU programs, use a smaller model (yolo8n) or the CPU build |
| `torch.cuda.is_available()` returns `False` | The NVIDIA driver is older than the installed CUDA build. Update the driver from <https://www.nvidia.com/drivers>, or run the installer again — it picks the CUDA build that the driver supports |
| `Could not find a version that satisfies the requirement torchvision` | Temporary problem of `download.pytorch.org`: the index page of torchvision returns no files for a while. The installer installs torch and torchvision separately and retries; simply run it again in a minute, or use `install_windows.bat -Cuda cu124` |
| `ImportError: DLL load failed` for PyTorch | Install the Microsoft Visual C++ Redistributable 2015–2022 (x64) |
| `pycocotools` fails to build | Install “Build Tools for Visual Studio” with the “Desktop development with C++” workload, or use Python 3.10–3.12 for which wheels exist |
| Video is not displayed in the GUI | Install [VLC](https://www.videolan.org/vlc/) and the [K-Lite Codec Pack](https://codecguide.com/download_k-lite_codec_pack_full.htm) (choose VLC as the player during setup) |
| The GUI starts but no model is found | Check the `best_model` structure from section 5 |
| The window opens and closes immediately | Start `installers\run_gui.bat` from the command prompt to see the error message |

If the problem is not listed here, run the GUI from the command prompt and copy the
full error text into a GitHub issue.
