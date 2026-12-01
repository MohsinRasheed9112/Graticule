"""Smoke the pinned native backends against a generated synthetic fixture."""
import argparse
from pathlib import Path

from graticule.common import Native, meets_recall, put_json, summarize


def verify(cli, fixture, output):
    native = Native(cli, output, production=True, threads=4)
    atlas = output / "faiss-atlas.bin"
    fit = native.call("fit-faiss", "fit", data=fixture / "reference.f32", out=atlas,
                      branch=8, depth=2, axes=4, chart_bits=16, seed=46017)
    common = dict(atlas=atlas, data=fixture / "a.f32", query=fixture / "a.queries.f32",
                  truth=fixture / "truth-a.txt", prepared=1, capacity=12, k=10, epsilon=-1,
                  seed=46017, repetitions=1)
    results = {"faiss_atlas": summarize(fit)}
    tasks = [
        ("faiss-kmeans", "normalizer", dict(runs=1, cells=12, tune_nprobe=.95)),
        ("superkmeans-ivf", "ivf-per-run", dict(runs=4, cells=8, tune_nprobe=.95, compact=1)),
        ("official-hnsw", "hnsw", dict(runs=4, M=16, ef_build=200, ef_search=128, compact=1)),
    ]
    for name, method, options in tasks:
        durable = output / name
        trace = native.call(name, "bench", method=method, durable_dir=durable, **common, **options)
        value = summarize(trace)
        if not meets_recall(value["recall"], .95):
            raise RuntimeError(f"{name} missed the synthetic recall target")
        if options.get("compact"):
            filename = "merged-ivf.bin" if method == "ivf-per-run" else "merged.hnsw"
            if "compact_seconds" not in value or not (durable / filename).stat().st_size:
                raise RuntimeError(f"{name} did not produce the compacted file")
        if method == "hnsw" and not meets_recall(value["hnsw_compacted_recall"], .95):
            raise RuntimeError("the merged HNSW graph missed the synthetic recall target")
        results[name] = value
    put_json(output / "summary.json", results)
    for name, row in results.items():
        print(name, f"recall={row['recall']:.4f}" if "recall" in row else "built",
              "compaction completed" if "compact_seconds" in row else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cli")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.cli, args.fixture, args.output)
