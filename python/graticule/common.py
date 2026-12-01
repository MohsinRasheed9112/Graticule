import hashlib
import json
from math import isclose
import os
import platform
import subprocess
from pathlib import Path
from statistics import fmean

import numpy as np

MAGIC = b"Graticule f32 matrix 1"
HEADER = len(MAGIC) + 20


def digest(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def put_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def matrix(path, values):
    values = np.asarray(values, dtype="<f4")
    if values.ndim != 2 or not all(values.shape):
        raise ValueError("expected a nonempty two-dimensional matrix")
    with open(path, "wb") as out:
        out.write(len(MAGIC).to_bytes(8, "little") + MAGIC)
        out.write(values.shape[1].to_bytes(4, "little") + values.shape[0].to_bytes(8, "little"))
        for start in range(0, len(values), 8192):
            out.write(np.ascontiguousarray(values[start:start + 8192]).tobytes())


def mapped(path):
    with open(path, "rb") as file:
        if int.from_bytes(file.read(8), "little") != len(MAGIC) or file.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"bad matrix header: {path}")
        d = int.from_bytes(file.read(4), "little")
        n = int.from_bytes(file.read(8), "little")
    if Path(path).stat().st_size != HEADER + 4 * n * d:
        raise ValueError(f"matrix length mismatch: {path}")
    return np.memmap(path, dtype="<f4", mode="r", offset=HEADER, shape=(n, d))


def environment(cli):
    commands = {
        "os": ["uname", "-a"], "cpu": ["lscpu"], "numa": ["numactl", "--hardware"],
        "ram": ["free", "-b"], "disk": ["lsblk", "-b", "-O"],
        "kernel": ["uname", "-r"], "gpu": ["nvidia-smi"],
        "compiler": ["c++", "--version"], "git_commit": ["git", "rev-parse", "HEAD"],
        "git_status": ["git", "status", "--porcelain"],
    }
    result = {"platform": platform.platform(), "architecture": platform.machine(),
              "cli_sha256": digest(cli), "python": platform.python_version(),
              "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    for key, cmd in commands.items():
        try:
            run = subprocess.run(cmd, text=True, capture_output=True, check=False)
            result[key] = run.stdout.strip() if run.returncode == 0 else None
        except FileNotFoundError:
            result[key] = None
    compiler = Path(cli).resolve().parent / "compile_commands.json"
    if compiler.exists():
        result["compile_commands"] = json.loads(compiler.read_text())
    return result


class Native:
    def __init__(self, cli, logs, production=False, threads=1):
        self.cli = str(Path(cli).resolve())
        self.logs = Path(logs)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.production = int(production)
        self.threads = threads

    def call(self, name, command, **values):
        path = self.logs / f"{name}.tsv"
        flags = {"production": self.production, "threads": self.threads, **values}
        args = [self.cli, command]
        for key, value in flags.items():
            if value is not None:
                args.extend(("--" + key.replace("_", "-"), str(value)))
        put_json(path.with_suffix(".command.json"), args)
        with path.open("w") as stdout, path.with_suffix(".stderr").open("w") as stderr:
            result = subprocess.run(args, stdout=stdout, stderr=stderr, check=False)
        if result.returncode:
            raise RuntimeError(f"{command} failed ({result.returncode}): {path.with_suffix('.stderr')}")
        return path


def read_run(path):
    metrics, queries = {}, []
    with open(path) as file:
        for line in file:
            fields = line.rstrip("\n").split("\t")
            if fields[0] == "M":
                metrics[fields[1]] = float(fields[2])
            elif fields[0] == "Q":
                query, repeat, ms, scanned, rerank, recall, coverage, ranges = fields[1:9]
                queries.append(dict(query=int(query), repetition=int(repeat), ms=float(ms),
                                    scanned=int(scanned), reranked=int(rerank), recall=float(recall),
                                    coverage=None if coverage == "-1" else float(coverage),
                                    ranges=int(ranges), ids=list(map(int, fields[9:]))))
    return metrics, queries


def meets_recall(observed, target):
    """Allow rounding at the precision of the native result log."""
    return observed >= target or isclose(observed, target, rel_tol=0, abs_tol=1e-12)


def summarize(path):
    metrics, q = read_run(path)
    if q:
        means = []
        for rep in sorted({v["repetition"] for v in q}):
            means.append(np.mean([v["ms"] for v in q if v["repetition"] == rep]))
        times = [v["ms"] for v in q]
        coverage = [v["coverage"] for v in q if v["coverage"] is not None]
        metrics.update(recall=fmean(v["recall"] for v in q),
                       coverage=float(np.mean(coverage)) if coverage else None,
                       scans=float(np.mean([v["scanned"] for v in q])),
                       median_mean_ms=float(np.median(means)), p50_ms=float(np.percentile(times, 50)),
                       p99_ms=float(np.percentile(times, 99)),
                       timing_rsd=float(np.std(means, ddof=1)/np.mean(means)) if len(means) > 1 else None)
    return metrics
