#!/bin/bash
# Double-click this file to start the FraudLens (macOS).
cd "$(dirname "$0")" || exit 1
clear
echo "============================================"
echo "   🛡️  FraudLens: starting up"
echo "============================================"

PY=""
for c in python3.12 python3.11 python3.13 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo ""
  echo "Python is not installed. Download it from https://www.python.org/downloads/"
  echo "then double-click this file again."
  read -r -p "Press Enter to close..." _; exit 1
fi

if [ ! -x ".venv/bin/python" ] || ! .venv/bin/python -c "import streamlit, pandas, pyarrow, altair, sklearn" >/dev/null 2>&1; then
  echo ""
  echo "First run: setting things up (about 1-2 minutes, only once)..."
  [ -x ".venv/bin/python" ] || "$PY" -m venv .venv || { echo "Could not create the environment."; read -r -p "Press Enter to close..." _; exit 1; }
  .venv/bin/python -m pip install --upgrade pip -q
  if ! .venv/bin/python -m pip install -q -r app/requirements.txt; then
    echo ""
    echo "Setup failed (are you connected to the internet?). Delete the .venv folder and try again."
    rm -rf .venv
    read -r -p "Press Enter to close..." _; exit 1
  fi
  echo "Setup complete."
fi

echo ""
echo "Opening the FraudLens in your web browser..."
echo "(Keep this window open while you use it. Close it to stop the app.)"
echo ""
.venv/bin/python -m streamlit run app/app.py --server.headless false --browser.gatherUsageStats false
