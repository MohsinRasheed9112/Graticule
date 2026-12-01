#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 6 ]]; then
    echo 'Usage: writer.sh x86_64|aarch64 atlas canonical-vectors id-offset runs output' >&2
    exit 2
fi
if [[ $(uname -s) != Linux || $(uname -m) != "$1" ]]; then
    echo 'Wrong writer host.' >&2
    exit 1
fi
diff_dir=$(cd "$(dirname "$0")/.." && pwd)
atlas_sha=$(sha256sum "$2" | cut -d' ' -f1)
[[ ! -e "$6/manifest" ]] || { echo 'Existing manifest; use its checkpoint.' >&2; exit 1; }
mkdir -p "$6"
lscpu -J > "$6/host-cpu.json"
lsblk -J -b > "$6/host-storage.json"
uname -a > "$6/host-kernel.log"
exec numactl --cpunodebind=0 --membind=0 "$diff_dir/build/graticule_cli" write \
    --production 1 --prepared 1 --threads 32 --seed 46017 --atlas "$2" \
    --atlas-hash "$atlas_sha" --data "$3" --offset "$4" --runs "$5" --out "$6"
