#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python"
exec python3 -m graticule.experiments configs/synthetic.json
