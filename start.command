#!/bin/bash
# Double-click (or run in Terminal) to start Duck Bleeper.
cd "$(dirname "$0")" || exit 1

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is needed. Install it from https://www.python.org/downloads/ and run this again."
  read -r -p "Press Return to close." _; exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "First run: setting things up (a couple of minutes)..."
  python3 -m venv .venv || { read -r -p "Could not create the environment. Press Return."; exit 1; }
  .venv/bin/python -m pip install --upgrade pip -q
fi
.venv/bin/python -m pip install -q -r requirements.txt || { read -r -p "Install failed. Press Return."; exit 1; }

.venv/bin/python app.py
