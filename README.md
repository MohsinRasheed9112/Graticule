# Graticule

Graticule gives every vector embedded by a given model a canonical address. A per-model atlas (a spherical k-means tree with per-leaf PCA charts) maps each vector to a 64-bit key, so segments, files and shards written by independent writers become co-partitioned sorted runs that can be merged and searched without rebuilding a partition. A small probe model, trained once per embedding model, ranks cells at query time. This repository contains the C++ engine, the command-line tool, and the Python drivers for the experiments in the paper.

## Repository layout

| Path | Contents |
|---|---|
| `include/graticule/`, `cpp/` | Atlas fitting and addressing, 1-bit RaBitQ residual codes, run files and manifests, cover construction, probe-guided search, baselines, managed collection |
| `cpp/main.cpp` | `graticule_cli`, the native tool that every experiment calls |
| `python/graticule/` | Dataset preparation, model encoding, exact ground truth, probe training, experiment drivers and the staged production pipeline |
| `integrations/quake/` | Bridge to the pinned Quake source |
| `configs/` | Synthetic profile, datasets, atlases, measurements, experiments and cloud settings |
| `scripts/` | Build, smoke test, production stage runner, writer and result upload |
| `tests/` | C++ unit and crash-recovery tests, RaBitQ conformance, Python tests, backend and interchange checks |

[DESIGN.md](DESIGN.md) maps the implementation to the paper. [LIMITATIONS.md](LIMITATIONS.md) lists protocol choices and known limitations. [DATA_ACCESS.md](DATA_ACCESS.md) lists every dataset and pinned dependency.

## Requirements

Linux (x86-64 or AArch64) or macOS, CMake 3.26 or newer, a C++20 compiler (tested with GCC 13), Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/). OpenMP is optional for the synthetic build. The production build also needs OpenMP, BLAS and LAPACK (for example OpenBLAS) and Eigen 3.4. On Ubuntu 24.04:

```sh
sudo apt install build-essential cmake libopenblas-dev liblapack-dev libeigen3-dev numactl fio
```

The production pipeline additionally needs a CUDA GPU for encoding and exact labels.

## Build and test

```sh
scripts/bootstrap.sh              # fetches pinned RaBitQ, builds, runs ctest
PYTHONPATH=python .venv/bin/python -m unittest discover -s tests -p 'test_python.py'
PATH="$PWD/.venv/bin:$PATH" scripts/smoke.sh
```

`scripts/bootstrap.sh production` instead fetches the pinned Faiss, SuperKMeans, HNSW merge and Quake sources, installs the cloud Python extras and builds with `-DGRATICULE_PRODUCTION=ON`. The baseline backends can then be checked against exact labels on a synthetic fixture:

```sh
PYTHONPATH=python .venv/bin/python tests/official_backends.py build/graticule_cli results/synthetic results/backends
```

`tests/interchange.py` writes runs with one build of the CLI and verifies the address and code bytes with another, for example an x86-64 and an AArch64 build.

The smoke test runs the three experiments (transfer, runs and interchange) end to end on generated data and writes them to `results/synthetic/`. Each native invocation records its arguments, stderr, a per-query TSV and a JSON summary under `raw/`. Nothing under `results/` is part of the repository.

## Managed collection

The CLI also manages a mutable on-disk collection. Pass the same `--atlas`, `--atlas-hash` (SHA-256 of the atlas file) and `--store` to each command.

| Command | Additional input |
|---|---|
| `live-create` | Optional `--data` FP32 matrix and `--offset` for IDs |
| `live-mutate` | `--operations` with one `upsert ID` or `delete ID` per line. Supply upsert vectors with `--data` in upsert order. |
| `live-refine` | `--capacity`, `--theta`, `--seed` |
| `live-query` | `--query` and `--capacity` for the canonical cover. Use `--private 1 --nprobe N` for a published private layout. |
| `live-compact` | Compacts the visible public runs. |
| `live-recover` | Validates the current snapshot and reclaims unreachable artifacts. |

Use `--prepared 1` when the matrix is already normalized. Each update batch accepts one operation per ID. A write invalidates the private layout for later snapshots, while readers that already opened it continue through compaction and recovery. `live-refine` reports the private share and the bytes of the private layout.

## Reproducing the paper

No datasets, embeddings or results are distributed with the code. Every number in the paper is produced by `python/graticule/pipeline.py`, which runs one stage per call and records a checkpoint, the config hashes and the raw command logs under the run root.

| Stage | Needs | Work |
|---|---|---|
| 1 | x86-64 Linux | Host identity and topology, instance-store check, read-size measurement with fio |
| 2 | CPU | Download or read the five corpora and query sets and check their counts |
| 3 | GPU | Build the text and image reference corpora, deduplicate, encode references |
| 4 | CPU | Fit atlases, chart-axis sweep and ablation atlases |
| 5 | CPU | Train and calibrate the probe for each model |
| 6 | GPU | Encode collections and queries, exact top-k labels with an FP64 spot check |
| 7 | CPU | Transfer experiment (Table 2) |
| 8 | CPU, NUMA | Runs experiment, including HNSW merge and Quake baselines (Table 3) |
| 9 | CPU, writer runs from both architectures | Cross-architecture interchange |

Before running:

1. Fill the `null` fields of `configs/aws.json` (AMIs, subnet, security group, instance profile and, optionally, a results bucket). `scripts/provision.sh --role x86 --log plan.json` prints the launch plan; add `--execute` to request the instance.
2. Set the gated input paths in `configs/datasets.json` (BioASQ files and YFCC metadata) and export `HF_TOKEN` for gated Hugging Face assets. See DATA_ACCESS.md.
3. On the x86 host, build the Quake bridge with `scripts/build-quake.sh` and export `GRATICULE_QUAKE_BRIDGE` with the path it prints.

Then run the stages in order. Each stage refuses to start until the previous one is complete.

```sh
export GRATICULE_RUN_ROOT=/path/to/run GRATICULE_SCRATCH=/mnt/scratch
scripts/run-stage.sh 1     # then 2, 3, ... 9
```

Stage 9 joins runs written on two architectures: run `scripts/writer.sh` for the BGE MS MARCO vectors on the x86-64 host (ID offset 0) and for the BGE BioASQ vectors on the AArch64 host (ID offset equal to the MS MARCO count), then list the two output directories in `atlases/bge/writer-runs.json` under the run root as `{"msmarco": {"writer_runs": DIR}, "bioasq": {"writer_runs": DIR}}`. `scripts/export-paper.py RUN_ROOT OUT` renders Tables 2 and 3 from a completed production run, and `scripts/upload.sh` copies the structured results and logs to S3. If a measured operating point (the read size or the number of chart axes) differs from the configured default, the pipeline stops and asks for an `accept-<key>.json` file in the run root, so that a changed setting is always recorded.
