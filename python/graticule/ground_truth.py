"""Brute-force, stable top-k over all stored vectors. GPU required for real data."""
import argparse
import json
import shutil
from pathlib import Path
import tempfile
import numpy as np

from .common import mapped, matrix, put_json


def ground_truth(paths, query_path, out, *, k=100, device="cuda", seed=7411, document_block=32768):
    out = Path(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".ground-truth-") as work:
        pending = Path(work) / out.name
        _ground_truth(paths, query_path, pending, k, device, seed, document_block)
        checked = pending.with_suffix(pending.suffix + ".fp64-check.json")
        if checked.exists():
            checked.replace(out.with_suffix(out.suffix + ".fp64-check.json"))
        pending.replace(out)


def _ground_truth(paths, query_path, out, k, device, seed, document_block):
    docs = [mapped(path) for path in paths]
    queries = mapped(query_path)
    if sum(map(len, docs)) < k:
        k = sum(map(len, docs))
    if device == "synthetic-cpu":
        data = np.concatenate(docs)
        ids = np.argsort(-(queries @ data.T), axis=1, kind="stable")[:, :k]
        np.savetxt(out, ids, fmt="%d")
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("production ground truth requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    chosen = np.random.default_rng(seed).choice(len(queries), max(1, (len(queries) + 99)//100), replace=False)
    observed = {}
    with open(out, "w") as file, torch.inference_mode():
        for qstart in range(0, len(queries), 128):
            q = torch.from_numpy(np.array(queries[qstart:qstart+128])).to(device)
            scores = torch.empty((len(q), 0), device=device)
            ids = torch.empty((len(q), 0), dtype=torch.long, device=device)
            base = 0
            for shard in docs:
                for start in range(0, len(shard), document_block):
                    x = torch.from_numpy(np.array(shard[start:start + document_block])).to(device)
                    block = q @ x.T
                    idx = torch.argsort(block, dim=1, descending=True, stable=True)[:, :k]
                    scores = torch.cat((scores, block.gather(1, idx)), dim=1)
                    ids = torch.cat((ids, idx + base + start), dim=1)
                    rank = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
                    scores, ids = scores.gather(1, rank), ids.gather(1, rank)
                base += len(shard)
            for i, row in enumerate(ids.cpu().numpy()):
                file.write(" ".join(map(str, row)) + "\n")
                if qstart + i in chosen:
                    observed[qstart+i] = row.copy()
    disagreements = []
    for index, gpu_ids in observed.items():
        q = np.array(queries[index], dtype=np.float64)
        best = []
        offset = 0
        for shard in docs:
            for start in range(0, len(shard), document_block):
                scores = np.array(shard[start:start + document_block], dtype=np.float64) @ q
                ranks = np.argsort(-scores, kind="stable")[:k]
                best = sorted(best + [(-scores[r], offset + start + r) for r in ranks])[:k]
            offset += len(shard)
        cpu_ids = [i for _, i in best]
        if cpu_ids != gpu_ids.tolist():
            disagreements.append(dict(query=index, fp32=gpu_ids.tolist(), fp64=cpu_ids))
    put_json(str(out) + ".fp64-check.json", {"checked": sorted(observed), "disagreements": disagreements})


def pool_ground_truth(query_a, query_b, truth_a, truth_b, queries, truth):
    """Concatenate the verified labels for the same ordered union of documents."""
    queries, truth = Path(queries), Path(truth)
    checked = {"checked": [], "disagreements": []}
    first, second = mapped(query_a), mapped(query_b)
    for source, offset in ((truth_a, 0), (truth_b, len(first))):
        result = json.loads(Path(str(source)+".fp64-check.json").read_text())
        checked["checked"].extend(i+offset for i in result["checked"])
        checked["disagreements"].extend({**row, "query": row["query"]+offset}
                                        for row in result["disagreements"])
    with tempfile.TemporaryDirectory(dir=truth.parent, prefix=".pooled-labels-") as work:
        pending_queries, pending_truth = Path(work)/queries.name, Path(work)/truth.name
        matrix(pending_queries, np.vstack((first, second)))
        with pending_truth.open("wb") as output:
            for source in (truth_a, truth_b):
                with Path(source).open("rb") as labels:
                    shutil.copyfileobj(labels, output)
        put_json(str(truth)+".fp64-check.json", checked)
        pending_queries.replace(queries)
        pending_truth.replace(truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", nargs="+", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    ground_truth(args.documents, args.queries, args.out, k=args.k, seed=args.seed)
