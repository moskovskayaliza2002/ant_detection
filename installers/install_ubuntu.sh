#!/usr/bin/env bash
# Installer for ant_detection on Ubuntu / Linux.
#
#   ./installers/install_ubuntu.sh              # CUDA wheel if an NVIDIA GPU is found
#   ./installers/install_ubuntu.sh --cpu        # CPU-only build of PyTorch
#   ./installers/install_ubuntu.sh --cuda cu118 # force a CUDA wheel
#   ./installers/install_ubuntu.sh --recreate   # delete .venv and start over
#
set -euo pipefail

# A sourced ROS environment adds its packages to PYTHONPATH.  The clean project
# virtual environment would then see launch-ros without its dependencies and pip
# reports a false conflict; the project does not use ROS, so clear the variables.
unset PYTHONPATH PYTHONHOME || true

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv"
PYTHON="$VENV/bin/python"
REQUIREMENTS="$ROOT/installers/requirements-linux.txt"

CUDA="auto"
CPU=0
RECREATE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu)      CPU=1; shift ;;
        --cuda)     CUDA="${2:?--cuda needs a value: auto, cu118, cu121 or cu124}"; shift 2 ;;
        --recreate) RECREATE=1; shift ;;
        -h|--help)
            sed -n '2,10p' "${BASH_SOURCE[0]}"
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

step() { printf '\n==> %s\n' "$1"; }
ok()   { printf '    %s\n' "$1"; }
fail() { printf '\nERROR: %s\n' "$1" >&2; exit 1; }

echo "ant_detection installer (Linux)"
echo "Project: $ROOT"

# ---------------------------------------------------------------- Python ----
step "Looking for Python 3.12"
BASE_PY="$(command -v python3 || true)"
[[ -n "$BASE_PY" ]] || fail "python3 was not found. Install it with: sudo apt install python3 python3-venv python3-pip"

VERSION="$("$BASE_PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
MAJOR="${VERSION%%.*}"
MINOR="${VERSION##*.}"
if [[ "$MAJOR" -ne 3 || "$MINOR" -ne 12 ]]; then
    fail "Python $VERSION found, but Python 3.12 is required."
fi
ok "Using Python $VERSION ($BASE_PY)"

# ------------------------------------------------------------------ venv ----
if [[ "$RECREATE" -eq 1 && -d "$VENV" ]]; then
    step "Removing the old virtual environment"
    rm -rf "$VENV"
fi

if [[ ! -x "$PYTHON" ]]; then
    step "Creating the virtual environment (.venv)"
    "$BASE_PY" -m venv "$VENV" || fail "Could not create the virtual environment. Install python3-venv: sudo apt install python3-venv"
else
    ok "Existing virtual environment found: $VENV"
fi

step "Updating pip, setuptools and wheel"
"$PYTHON" -m pip install --upgrade pip setuptools wheel --quiet

# ---------------------------------------------------------------- PyTorch ---
# The pair is pinned on purpose: torch 2.5.1 is the last release where
# torch.load() still defaults to weights_only=False.  ultralytics 8.2 (used by
# this project) relies on that default when it loads a .pt checkpoint; with
# torch >= 2.6 loading the models fails with "Weights only load failed".
TORCH_VERSION="2.5.1"
TORCHVISION_VERSION="0.20.1"

# Pick the CUDA build that the installed driver can actually run: a CUDA 12
# wheel does not work on a driver that supports only CUDA 11.
DRIVER_CUDA=""
if command -v nvidia-smi >/dev/null 2>&1; then
    DRIVER_CUDA="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1)"
fi

CUDA_TAG=""
if [[ "$CPU" -eq 0 ]]; then
    if [[ "$CUDA" != "auto" ]]; then
        CUDA_TAG="$CUDA"
    elif [[ -n "$DRIVER_CUDA" ]]; then
        if awk "BEGIN{exit !($DRIVER_CUDA >= 12.4)}"; then
            CUDA_TAG="cu124"
        elif awk "BEGIN{exit !($DRIVER_CUDA >= 12.0)}"; then
            CUDA_TAG="cu121"
        elif awk "BEGIN{exit !($DRIVER_CUDA >= 11.0)}"; then
            CUDA_TAG="cu118"
        fi
    elif command -v nvidia-smi >/dev/null 2>&1; then
        CUDA_TAG="cu121"
    fi
fi

if [[ -n "$CUDA_TAG" ]]; then
    INDEX_URL="https://download.pytorch.org/whl/$CUDA_TAG"
    step "Installing PyTorch $TORCH_VERSION with CUDA ($CUDA_TAG) support"
    if [[ -n "$DRIVER_CUDA" ]] && awk "BEGIN{exit !($DRIVER_CUDA < 12.0)}"; then
        echo "    The NVIDIA driver supports CUDA $DRIVER_CUDA, so the CUDA 11.8 build is used."
        echo "    Update the driver to use a faster CUDA 12 build."
    fi
else
    INDEX_URL="https://download.pytorch.org/whl/cpu"
    step "Installing PyTorch $TORCH_VERSION (CPU build)"
    if [[ "$CPU" -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1; then
        echo "    The NVIDIA driver is too old for CUDA 11.8, the CPU build is used."
    fi
fi

install_package() {
    local package="$1"
    shift
    local extra=("$@")
    for attempt in 1 2 3; do
        if "$PYTHON" -m pip install "$package" --index-url "$INDEX_URL" \
                --retries 5 --timeout 120 "${extra[@]}"; then
            return 0
        fi
        if [[ "$attempt" -lt 3 ]]; then
            echo "    attempt $attempt failed, retrying in 5 s..."
            sleep 5
        fi
    done
    return 1
}

# Two steps on purpose: if the index page of torchvision is temporarily
# unavailable, the 2.4 GB torch wheel is not downloaded again by every retry.
install_package "torch==$TORCH_VERSION" || \
    fail "PyTorch installation failed (index: $INDEX_URL). Check the internet connection or the proxy settings and run the installer again."

install_package "torchvision==$TORCHVISION_VERSION" --no-cache-dir || fail "torch $TORCH_VERSION is installed, but torchvision $TORCHVISION_VERSION could not be downloaded from $INDEX_URL.
This is usually a temporary problem of download.pytorch.org. Try to run the installer again in a minute, or use another CUDA index: ./installers/install_ubuntu.sh --cuda cu124"

# ----------------------------------------------------------- dependencies ---
step "Installing project dependencies (requirements-linux.txt)"
"$PYTHON" -m pip install -r "$REQUIREMENTS"

# ---------------------------------------------------------------- check ----
step "Checking the installation"
"$PYTHON" - <<'PY'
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
PY

if [[ -n "$CUDA_TAG" ]] && ! "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo
    echo "WARNING: the CUDA build is installed, but the GPU is not available."
    echo "The NVIDIA driver is probably older than CUDA $CUDA_TAG."
    echo "Update the driver and run the installer again, or use the CPU build:"
    echo "  ./installers/install_ubuntu.sh --cpu"
fi

# The video preview in the GUI is decoded by GStreamer (Qt Multimedia).
if ! command -v gst-inspect-1.0 >/dev/null 2>&1 || ! gst-inspect-1.0 avdec_h264 >/dev/null 2>&1; then
    echo
    echo "NOTE: the GStreamer H.264/MP4 decoder was not found — the video preview in the GUI may not work."
    echo "      Install it with:"
    echo "      sudo apt install gstreamer1.0-libav gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-tools"
fi

cat <<EOF

Installation completed successfully.

Next steps:
  1. Download the model weights and put them into: $ROOT/best_model
     (see docs/en/models.md for the folder layout and the links)
  2. Start the GUI:            ./installers/run_gui.sh
  3. Full instruction:         docs/en/install-ubuntu.md

EOF
