#!/bin/bash
# Double-click this file in Finder to start the SONAR web app.
# First run: creates a Python environment and installs packages (a few minutes).
# After that it starts in seconds and opens http://127.0.0.1:5050 in your browser.

cd "$(dirname "$0")" || exit 1
echo ""
echo "  ===  SONAR · BD-USBench  ==="
echo ""

pause_exit() { echo ""; read -r -p "  Press Enter to close..." _; exit 1; }

# Python >= 3.10 is required. macOS ships 3.9, so look for a newer one first.
py_ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; }
PY=""
for cand in python3.13 python3.12 python3.11 python3.10 \
            /opt/homebrew/bin/python3 /usr/local/bin/python3 \
            /Library/Frameworks/Python.framework/Versions/3.1{3,2,1,0}/bin/python3 \
            python3; do
  if command -v "$cand" >/dev/null 2>&1 && py_ok "$cand"; then PY="$(command -v "$cand")"; break; fi
done

if [ -z "$PY" ]; then
  echo "  SONAR needs Python 3.10 or newer. This Mac only has $(python3 --version 2>&1 || echo 'no Python')."
  echo ""
  echo "  Fix (one time, about 2 minutes):"
  echo "    1. Download and install Python 3.12 from the page that is opening now"
  echo "       (python.org → 'macOS 64-bit universal2 installer')."
  echo "    2. Double-click 'Start SONAR.command' again."
  open "https://www.python.org/downloads/macos/" 2>/dev/null
  pause_exit
fi
echo "  Using $("$PY" --version) ($PY)"

# Rebuild the environment if it is missing, half-installed, or uses an old Python.
if [ ! -f ".venv/.sonar-ready" ] || ! py_ok ".venv/bin/python"; then
  echo "  First run: setting up (this takes a few minutes)..."
  rm -rf .venv
  "$PY" -m venv .venv || { echo "  Could not create the environment."; pause_exit; }
  .venv/bin/pip install -q -U pip
  if .venv/bin/pip install -q -r requirements-local.txt -r webapp/requirements.txt \
     && .venv/bin/pip install -q -e .; then
    touch .venv/.sonar-ready
    echo "  Setup complete."
  else
    echo ""; echo "  Install failed, see the messages above."
    pause_exit
  fi
fi

PORT="${SONAR_PORT:-5050}"
( sleep 3 && open "http://127.0.0.1:${PORT}" ) &
echo "  Keep this window open while you use SONAR. Close it (or press Ctrl+C) to stop."
.venv/bin/python -m webapp.app
