# Installation on Ubuntu / Linux

[**English**](install-ubuntu.md) | [Русский](../ru/install-ubuntu.md)

The project runs on Ubuntu 20.04, 22.04 and 24.04 (it also works on other
distributions, the commands for the package manager may differ).
The installation is the same as on Windows: a virtual environment plus a
requirements file, only the commands are different.

## Table of contents

* [1. What you need](#1-what-you-need)
* [2. System packages](#2-system-packages)
* [3. Download the project](#3-download-the-project)
* [4. Run the installer](#4-run-the-installer)
* [5. Model weights](#5-model-weights)
* [6. Launch](#6-launch)
* [7. Manual installation](#7-manual-installation)
* [8. CUDA and PyTorch](#8-cuda-and-pytorch)
* [9. Troubleshooting](#9-troubleshooting)

## 1. What you need

| Component | Requirement |
| --- | --- |
| OS | Ubuntu 20.04 / 22.04 / 24.04, 64-bit |
| Python | 3.12 (`python3 --version`) |
| Disk space | ~5 GB for the environment, plus space for videos and results |
| RAM | 8 GB minimum, 16 GB recommended |
| GPU | optional, NVIDIA + driver + CUDA (see [section 8](#8-cuda-and-pytorch)) |

## 2. System packages

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip python3-dev \
                    build-essential git libgl1 libglib2.0-0
```

PyQt5 needs a few X11 libraries. On a desktop Ubuntu they are already installed;
on a minimal system add:

```bash
sudo apt install -y libxcb-xinerama0 libxcb-cursor0 libxkbcommon-x11-0 \
                    libegl1 libxrandr2 libxi6 libsm6 libice6
```

The video preview in the GUI is decoded by GStreamer (Qt Multimedia). If no
H.264/MP4 decoder is installed, the preview stays black and Qt prints
`No decoder available for type 'video/mpeg...'`; install the plugins:

```bash
sudo apt install -y gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
                    gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
                    gstreamer1.0-libav gstreamer1.0-tools
```

`ffmpeg` and `vlc` are optional helpers for inspecting the videos outside the
application:

```bash
sudo apt install -y ffmpeg vlc
```

## 3. Download the project

```bash
cd ~
git clone <repository-url> ant_detection
cd ant_detection
```

## 4. Run the installer

```bash
chmod +x installers/install_ubuntu.sh
./installers/install_ubuntu.sh
```

The script creates `.venv`, installs PyTorch (CUDA build if `nvidia-smi` is
available) and all dependencies, then checks the imports.

Options:

| Command | What it does |
| --- | --- |
| `./installers/install_ubuntu.sh` | CUDA build matching the driver (detected with `nvidia-smi`); CPU otherwise |
| `./installers/install_ubuntu.sh --cpu` | Force the CPU build |
| `./installers/install_ubuntu.sh --cuda cu118` | Force a CUDA wheel: `cu118`, `cu121` or `cu124` |
| `./installers/install_ubuntu.sh --recreate` | Delete `.venv` and install from scratch |

## 5. Model weights

Download the weights (links are in [Models](models.md)) and create the folder
structure:

```
best_model/
├── polygon_yolo/weights/best.pt
├── natural_sub_yolo/weights/best.pt
└── resnet_best.pth
```

## 6. Launch

```bash
cd ~/ant_detection
bash installers/run_gui.sh
```

or directly:

```bash
source .venv/bin/activate
python gui/desktop.py
```

The [GUI guide](gui.md) explains how to work with the window.

## 7. Manual installation

```bash
cd ~/ant_detection
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r installers/requirements-linux.txt

python gui/desktop.py
```

## 8. CUDA and PyTorch

If you have an NVIDIA graphics card, the GPU can speed up detection by 5–20 times.
The full step-by-step instruction (driver, `nvidia-smi`, CUDA toolkit, checking
`torch.cuda.is_available()`) is in a separate page: [CUDA installation](install-cuda.md).

Quick check that PyTorch sees the GPU:

```bash
source .venv/bin/activate
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

## 9. Troubleshooting

| Problem | Solution |
| --- | --- |
| `python3 -m venv`: `ensurepip is not available` | `sudo apt install python3-venv python3-pip` |
| `Could not load the Qt platform plugin "xcb"` | Install the X11 libraries from section 2, or run with `QT_DEBUG_PLUGINS=1` to see which one is missing |
| `libGL.so.1: cannot open shared object file` | `sudo apt install libgl1` |
| `nvidia-smi: command not found` but a GPU exists | Install the proprietary driver: `sudo ubuntu-drivers autoinstall`, then reboot |
| `torch.cuda.is_available()` is `False` | The installed PyTorch build does not match the driver; reinstall with the CUDA version supported by the driver (`nvidia-smi` shows it), or update the driver (see [CUDA installation](install-cuda.md)) |
| A remote server without a display | The GUI needs a display. Use X11 forwarding (`ssh -X`), or run the CLI scripts (see [Running scripts](scripts.md)) |
| `Permission denied` when starting the .sh | `chmod +x installers/*.sh` |
| Video preview is black; `No decoder available for type 'video/mpeg...'` or `Your GStreamer installation is missing a plug-in` | Install the GStreamer plugins from section 2 (in particular `gstreamer1.0-libav` for H.264/MP4) |
| During installation: `launch-ros ... requires pyyaml, which is not installed` | The shell has a ROS environment sourced (`PYTHONPATH`). The project does not need ROS; the current installer clears `PYTHONPATH` itself. For an older checkout run `unset PYTHONPATH` before the installer, or `installers/install_ubuntu.sh --recreate` |
