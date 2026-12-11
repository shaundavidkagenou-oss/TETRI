#!/usr/bin/env bash
# One-shot setup for TETRI Bot.
#
#   ./setup.sh
#
# Installs the Python dependencies (numpy, Pillow, mss + a key backend) and on
# Debian/Ubuntu also the system bits tkinter needs.
set -euo pipefail

cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
echo "== TETRI Bot setup =="
$PY -V

echo
echo "-- python packages --"
$PY -m pip install --upgrade pip >/dev/null 2>&1 || true
$PY -m pip install -r requirements.txt

if ! $PY -c "import tkinter" >/dev/null 2>&1; then
  echo
  echo "-- tkinter is missing --"
  case "$(uname -s)" in
    Linux)
      if command -v apt-get >/dev/null 2>&1; then
        echo "Installing python3-tk (sudo may ask for your password)..."
        sudo apt-get install -y python3-tk x11-utils xdotool || true
      else
        echo "Install the tkinter package for your distribution"
        echo "  Fedora : sudo dnf install python3-tkinter"
        echo "  Arch   : sudo pacman -S tk"
      fi
      ;;
    Darwin)
      echo "Install Python from python.org (the Homebrew build has no Tk by default):"
      echo "  brew install python-tk"
      ;;
    *)
      echo "Re-run the Python installer and keep the 'tcl/tk' option ticked."
      ;;
  esac
fi

echo
echo "-- doctor --"
$PY main.py --doctor || true
