#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python"
exec uv run --locked --extra aws python -m graticule.aws_ops provision "$@"
