#!/usr/bin/env bash
# Starts the desktop application from the project virtual environment.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Do not inherit packages of a sourced ROS/conda environment.
unset PYTHONPATH PYTHONHOME || true

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    echo "The virtual environment was not found."
    echo "Run ./installers/install_ubuntu.sh first."
    exit 1
fi

cd "$ROOT"
exec "$ROOT/.venv/bin/python" "gui/desktop.py" "$@"
