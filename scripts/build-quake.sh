#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Activate the x86 host's PyTorch CPU environment before invoking this script.
source_dir=$(cd "${QUAKE_SOURCE:-build-dependencies/quake}" && pwd)
pin=0651c88c5c71343191ef06ee4ed292cb4a01e1aa
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$pin" ]] ||
    [[ -n $(git -C "$source_dir" status --porcelain --untracked-files=no) ]]; then
    echo "Quake requires an unmodified checkout of $pin." >&2
    exit 1
fi
git -C "$source_dir" submodule update --init --checkout
torch_dir=$(python3 -c 'import torch; assert torch.version.cuda is None and torch.__version__.split("+")[0] == "2.7.1", "use CPU PyTorch 2.7.1 for Quake"; print(torch.utils.cmake_prefix_path)')
cxx11_abi=$(python3 -c 'import torch; print("ON" if torch.compiled_with_cxx11_abi() else "OFF")')
jobs=${GRATICULE_BUILD_JOBS:-8}
build_root="$PWD/build-dependencies"
native="$build_root/quake-native"
bridge="$build_root/quake-bridge"

cmake -S "$source_dir" -B "$native" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_TESTING=OFF -DBUILD_TESTS=OFF \
    -DQUAKE_ENABLE_GPU=OFF -DQUAKE_SET_ABI_MODE="$cxx11_abi" -DCMAKE_PREFIX_PATH="$torch_dir"
cmake --build "$native" --target quake_c --parallel "$jobs"
cmake -S integrations/quake -B "$bridge" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$torch_dir" -DQUAKE_SOURCE="$source_dir" -DQUAKE_LIBRARY="$native/libquake_c.so"
cmake --build "$bridge" --parallel "$jobs"
printf 'GRATICULE_QUAKE_BRIDGE=%s/graticule_quake\n' "$bridge"
