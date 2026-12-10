#!/bin/bash
# Starts SONAR in DEMO MODE: a tiny practice model + synthetic test images
# from the demo/ folder, so you can try every feature without the real data.
# Your real results/, data/ and history/ folders are not touched.
# Run "Start SONAR.command" once first so the Python environment exists.

cd "$(dirname "$0")" || exit 1
if [ ! -f ".venv/.sonar-ready" ]; then
  echo "  Run 'Start SONAR.command' once first (it sets up Python), then try again."
  read -r -p "  Press Enter to close..." _; exit 1
fi
if [ ! -d "demo/results" ]; then
  echo "  Building the demo (about a minute)..."
  .venv/bin/python -m webapp.make_demo || { read -r -p "  Press Enter to close..." _; exit 1; }
fi
export SONAR_DEMO=1 SONAR_RESULTS_DIR=demo/results SONAR_DATA_DIR=demo/data SONAR_HISTORY_DIR=demo/history
PORT="${SONAR_PORT:-5050}"
echo ""; echo "  ===  SONAR · DEMO MODE  ==="; echo ""
( sleep 3 && open "http://127.0.0.1:${PORT}" ) &
echo "  Keep this window open while you use the demo. Close it (or press Ctrl+C) to stop."
.venv/bin/python -m webapp.app
