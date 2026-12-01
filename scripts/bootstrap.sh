#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build-dependencies
fetch() {
    local name=$1 url=$2 revision=$3
    local dir="build-dependencies/$name"
    if [ ! -d "$dir/.git" ]; then
        git clone --filter=blob:none --no-checkout "$url" "$dir"
    fi
    git -C "$dir" fetch --depth 1 origin "$revision"
    git -C "$dir" checkout --detach "$revision"
}
fetch rabitq https://github.com/VectorDB-NTU/RaBitQ-Library.git 9868b0edd913d29556beb86512c4be0363617846
if [[ ${1:-} == production ]]; then
    fetch graph https://github.com/JingLiuchang/hnsw-merge.git 854e68eb8065b2fc70dbade3384030fcf5808476
    fetch quake https://github.com/marius-team/quake.git 0651c88c5c71343191ef06ee4ed292cb4a01e1aa
    uv sync --locked --extra aws
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DGRATICULE_PRODUCTION=ON -DRABITQ_SOURCE="$PWD/build-dependencies/rabitq" \
        -DHNSW_MERGE_SOURCE="$PWD/build-dependencies/graph"
else
    uv sync --locked
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DRABITQ_SOURCE="$PWD/build-dependencies/rabitq"
fi
cmake --build build --parallel "${GRATICULE_BUILD_JOBS:-8}"
ctest --test-dir build --output-on-failure
