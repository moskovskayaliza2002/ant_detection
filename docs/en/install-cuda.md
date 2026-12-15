# Installing CUDA for PyTorch (Ubuntu)

[**English**](install-cuda.md) | [Русский](../ru/install-cuda.md)

This page is only needed if you want to use an NVIDIA GPU. The installer
(`installers/install_ubuntu.sh`) already installs the CUDA build of PyTorch —
you only need a compatible driver on the system.

## Step 1. Choose the CUDA version

Open <https://pytorch.org/get-started/locally/> and look at the versions that are
offered for the current PyTorch release. The CUDA version is limited by the
driver, not by the graphics card model.

## Step 2. Check the driver

```bash
nvidia-smi
```

The top-right corner shows the driver version and the maximum CUDA version it
supports. The compatibility table is here:
<https://docs.nvidia.com/deploy/cuda-compatibility/index.html#binary-compatibility__table-toolkit-driver>

If the command is not found but the card is present, install the driver:

```bash
ubuntu-drivers devices          # see the recommended version
sudo apt install nvidia-driver-535
sudo reboot
```

## Step 3. Install the CUDA toolkit (optional)

PyTorch wheels already contain the CUDA runtime, so the toolkit is only needed
for compiling custom extensions:

```bash
sudo apt update
sudo apt install -y nvidia-cuda-toolkit nvidia-cuda-dev
nvcc --version
```

## Step 4. Install the matching PyTorch build

Inside the project virtual environment:

```bash
source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Choose `cu118`, `cu121` or `cu124` according to the driver.

## Step 5. Check

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"
```

If you see `True`, everything is ready. If `False`, the CUDA build of PyTorch does
not match the driver — install another wheel (for example `cu118` for older
drivers) or update the driver.
