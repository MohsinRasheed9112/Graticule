"""Acquire and compare the pinned image reference to the official test image set."""
import json
from pathlib import Path
import subprocess

import numpy as np

from .common import digest, mapped, put_json
from .datasets import lines, write_jsonl
from .prepare import encode_model


def image_reference(cfg, model, yfcc, root):
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("exact image deduplication requires CUDA")
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/"reference.jsonl"
    if manifest.exists():
        return manifest
    snapshot=Path(snapshot_download(cfg["dataset"],repo_type="dataset",revision=cfg["revision"],
                                    allow_patterns=["*.parquet"],token=True))
    shards=list(sorted(snapshot.rglob("*.parquet")))
    if not shards:
        raise ValueError("pinned image reference contains no parquet shards")
    rng=np.random.default_rng(cfg["sampler_seed"])
    order=rng.permutation(len(shards))
    if not (root/"yfcc-dedup.f32").exists():
        encode_model(model,yfcc,root/"yfcc-dedup.f32","document")
    test=mapped(root/"yfcc-dedup.f32")
    failures,downloaded,removed,seen=0,0,0,0
    selected=[]
    # Whole data shards are consumed at a time so the acquisition can be
    # restarted at shard boundaries. Ordering is by pinned shard and row.
    for shard_idx in order:
        source=shards[int(shard_idx)]
        content=root/f"shard-{shard_idx}"
        content.mkdir(exist_ok=True)
        progress=content/"kept.jsonl"
        if progress.exists():
            selected.extend(lines(progress))
            if len(selected)>=cfg["reference_count"]:break
            continue
        images=content/"images"
        command=["img2dataset","--url_list",str(source),"--input_format","parquet",
                 "--url_col","URL","--caption_col","TEXT","--output_format","files",
                 "--output_folder",str(images),"--image_size","256","--resize_mode","no",
                 "--processes_count","16","--thread_count","64","--incremental_mode","incremental"]
        subprocess.run(command,check=True)
        candidates=[]
        attempts=pq.ParquetFile(source).metadata.num_rows
        for info in sorted(images.rglob("*.json")):
            row=json.loads(info.read_text())
            if row.get("status")!="success":
                continue
            jpg, txt=info.with_suffix(".jpg"),info.with_suffix(".txt")
            if not jpg.exists() or not txt.exists():
                continue
            candidates.append({"_id":f"{shard_idx}:{info.stem}", "path":str(jpg),
                               "url":row.get("url",""),"text":txt.read_text().strip()})
        seen+=attempts;downloaded+=len(candidates); failures+=attempts-len(candidates)
        if not candidates:
            write_jsonl(progress,[])
            continue
        manifest_candidate=content/"downloaded.jsonl"
        write_jsonl(manifest_candidate,candidates)
        encoded=content/"images.f32"
        encode_model(model,manifest_candidate,encoded,"document")
        sample=mapped(encoded)
        keep=np.ones(len(sample),dtype=bool)
        torch.backends.cuda.matmul.allow_tf32=False
        for i in range(0,len(sample),256):
            a=torch.from_numpy(np.array(sample[i:i+256])).to("cuda")
            threshold=cfg["similarity_threshold"]
            best=torch.full((len(a),),-float("inf"),device="cuda")
            for j in range(0,len(test),32768):
                b=torch.from_numpy(np.array(test[j:j+32768])).to("cuda")
                best=torch.maximum(best,(a @ b.T).amax(1))
            keep[i:i+len(a)]=best.cpu().numpy()<threshold
        held=[row for row,valid in zip(candidates,keep) if valid]
        removed+=len(candidates)-len(held)
        write_jsonl(progress,held)
        put_json(content/"dedup.json",dict(attempts=attempts, downloaded=len(candidates),
                                            failures=attempts-len(candidates), removed=len(candidates)-len(held)))
        selected.extend(held)
        if len(selected)>=cfg["reference_count"]:break
    if len(selected)<cfg["reference_count"]:
        raise ValueError("unable to acquire the full deduplicated image reference")
    write_jsonl(manifest,selected[:cfg["reference_count"]])
    totals={k:0 for k in ("attempts","downloaded","failures","removed")}
    for p in root.glob("shard-*/dedup.json"):
        for key,value in json.loads(p.read_text()).items():totals[key]+=value
    put_json(root/"dedup.json",dict(**totals, dataset=cfg["dataset"], revision=cfg["revision"],
        success_rate=totals["downloaded"]/totals["attempts"], reference_sha256=digest(manifest),
        threshold=cfg["similarity_threshold"], test_documents=len(test)))
    return manifest
