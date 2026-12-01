"""Freeze strong build configurations on disjoint MS MARCO training queries."""
from pathlib import Path
from .common import Native, mapped, put_json, summarize


def validate(cli, root, data, query, atlas, capacity, cfg, truth):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    truth=Path(truth)
    if not truth.is_file():
        raise FileNotFoundError(f"Stage 6 GPU validation ground truth is missing: {truth}")
    n=Native(cli,root/"raw",production=True,threads=cfg["threads"])
    base=dict(atlas=atlas,data=data,query=query,truth=truth,capacity=capacity,prepared=1,
              k=cfg["k"],epsilon=cfg["rabitq_epsilon"],seed=cfg["seed"],
              repetitions=cfg["repetitions"])
    total=len(mapped(data))
    out={"nlist":{},"hnsw_validated":{},"validation_queries":str(query)}
    for s in cfg["runs"]:
        ivf=[]
        for k in cfg["validation"]["ivf_nlist"]:
            if k>total//s:
                continue
            log=n.call(f"ivf-{s}-{k}","bench",method="ivf-per-run",runs=s,cells=k,tune_nprobe=cfg["recall"],**base)
            stats=summarize(log)
            ivf.append((stats["median_mean_ms"],k,stats["nprobe"]))
        if not ivf:
            raise RuntimeError("no viable per-run IVF configuration in the validation grid")
        best=min(ivf)
        out["nlist"][str(s)]=best[1]
        graph=[]
        for m in cfg["validation"]["hnsw_M"]:
            for ef in cfg["validation"]["hnsw_ef_construction"]:
                log=n.call(f"hnsw-{s}-{m}-{ef}","bench",method="hnsw",runs=s,M=m,ef_build=ef,
                           ef_max=cfg["validation"]["hnsw_ef_search_max"],tune_ef=cfg["recall"],**base)
                stats=summarize(log)
                graph.append((stats["median_mean_ms"],m,ef))
        top=min(graph)
        out["hnsw_validated"][str(s)]={"M":top[1],"ef_build":top[2],
                                      "ef_max":cfg["validation"]["hnsw_ef_search_max"]}
        if s==1:
            out["quake_nprobe"]=int(best[2])
    put_json(root/"baseline-validation.json",out)
    return out
