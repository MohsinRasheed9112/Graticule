#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GRATICULE_RUN_ROOT:?set the run root for checkpoints and outputs}"
: "${GRATICULE_SCRATCH:?set the instance-store scratch path}"
export PYTHONPATH="$PWD/python"
runner=(uv run --locked --extra aws python -m graticule.pipeline "$@"
    --root "$GRATICULE_RUN_ROOT" --scratch "$GRATICULE_SCRATCH")
if [[ ${1:-} == 8 || ${1:-} == 9 ]]; then
    export OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=32
    exec numactl --cpunodebind=0 --membind=0 "${runner[@]}"
fi
exec "${runner[@]}"
