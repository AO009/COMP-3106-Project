#!/usr/bin/env bash
# One-time setup for the COMP 3106 project (macOS / Linux).
#
#   ./setup.sh               create .venv, install packages, build data/weekly.csv, run tests
#   ./setup.sh --rebuild     also rebuild data/weekly.csv even if it exists
#   ./setup.sh --no-tests    skip the test suite
#
# Needs Python 3.10+ (set PYTHON=/path/to/python3 to choose one) and the
# StudentLife dataset extracted to data/dataset/ (not downloaded by this script).
# Safe to run again: existing steps are skipped or refreshed.

set -euo pipefail
cd "$(dirname "$0")"  # always run from the repo root

PYTHON="${PYTHON:-python3}"
VENV=".venv"
REBUILD=0
RUN_TESTS=1
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --no-tests) RUN_TESTS=0 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (try --help)"; exit 1 ;;
  esac
done

step() { printf '\n==> %s\n' "$1"; }

step "Checking Python"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python not found ('$PYTHON'). Install Python 3.10+ or set PYTHON=/path/to/python3."
  exit 1
fi
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "Python 3.10+ needed; '$PYTHON' is $("$PYTHON" --version 2>&1)."
  exit 1
fi
echo "Using $("$PYTHON" --version 2>&1)"

step "Virtual environment ($VENV)"
if [ ! -x "$VENV/bin/python" ]; then
  "$PYTHON" -m venv "$VENV"
  echo "Created $VENV"
else
  echo "$VENV already exists"
fi
PY="$VENV/bin/python"

step "Installing packages from requirements.txt"
"$PY" -m pip install --quiet --upgrade pip
"$PY" -m pip install --quiet -r requirements.txt
echo "Packages installed"

step "StudentLife data"
if [ ! -d data/dataset/EMA ] || [ ! -d data/dataset/education ]; then
  echo "data/dataset/ is missing or incomplete (need data/dataset/EMA and data/dataset/education)."
  echo "Download the StudentLife dataset and extract it so those folders exist, then rerun ./setup.sh"
  exit 1
fi
if [ ! -f data/weekly.csv ] || [ "$REBUILD" -eq 1 ]; then
  "$PY" src/load_data.py
else
  echo "data/weekly.csv already exists (use --rebuild to regenerate it)"
fi

if [ "$RUN_TESTS" -eq 1 ]; then
  step "Running tests"
  MPLBACKEND=Agg "$PY" -m pytest -q
fi

step "Done. Try the demo:"
cat <<'EOF'
  ./demo.sh --example A                     # calmer than predicted
  ./demo.sh --example B --compare-presets   # all presets side by side
  ./demo.sh --past demo/past_example.csv --future demo/future_example.csv
  ./demo.sh --help                          # every option
EOF
