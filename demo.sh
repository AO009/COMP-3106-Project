#!/usr/bin/env bash
# Run the what-if demo with the project's virtual environment (no activation needed).
# All options are passed through to src/whatif_cli.py, e.g.
#   ./demo.sh --example A --compare-presets
#   ./demo.sh --past demo/past_example.csv --future demo/future_example.csv
# Run ./setup.sh once first.

set -euo pipefail
cd "$(dirname "$0")"  # always run from the repo root

if [ ! -x .venv/bin/python ] || [ ! -f data/weekly.csv ]; then
  echo "Not set up yet: run ./setup.sh first."
  exit 1
fi
exec .venv/bin/python src/whatif_cli.py "$@"
