#!/bin/bash
# Double-click this file in Finder to start the SONAR web app.
# First run: creates a Python environment and installs packages (a few minutes).
# After that it starts in seconds and opens http://127.0.0.1:5050 in your browser.

cd "$(dirname "$0")" || exit 1
echo ""
echo "  ===  SONAR · BD-USBench  ==="
echo ""

if ! command -v python3 >/dev/null 2>&1; then
  echo "  Python 3 is not installed. Get it from https://www.python.org/downloads/ then double-click this file again."
  read -r -p "  Press Enter to close..." _
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "  First run: setting up (this takes a few minutes)..."
  python3 -m venv .venv || { echo "  Could not create the environment."; read -r _; exit 1; }
  .venv/bin/pip install -q -U pip
  .venv/bin/pip install -q -r requirements-local.txt -r webapp/requirements.txt \
    && .venv/bin/pip install -q -e . \
    || { echo ""; echo "  Install failed, see the messages above."; read -r -p "  Press Enter to close..." _; exit 1; }
  echo "  Setup complete."
fi

PORT="${SONAR_PORT:-5050}"
( sleep 3 && open "http://127.0.0.1:${PORT}" ) &
echo "  Keep this window open while you use SONAR. Close it (or press Ctrl+C) to stop."
.venv/bin/python -m webapp.app
