import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from . import probe
from .common import Native, digest, environment, mapped, matrix, meets_recall, put_json, summarize
from .ground_truth import ground_truth


def synthetic(root, seed):
    rng = np.random.default_rng(seed)
    d = 16
    axes = rng.normal(size=(8, d))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)

    def draws(n, mixture):
        data = axes[rng.choice(8, n, p=mixture)] + rng.normal(0, 0.20, (n, d))
        return (data / np.linalg.norm(data, axis=1, keepdims=True)).astype("f4")

    uniform = [1/8] * 8
    matrix(root / "reference.f32", draws(768, uniform))
    matrix(root / "reference_queries.f32", draws(32, uniform))
    for name, n, mixture in (("a", 288, uniform), ("b", 224, [.45, .35, .05, .05, .025, .025, .025, .025])):
        matrix(root / f"{name}.f32", draws(n, mixture))
        matrix(root / f"{name}.queries.f32", draws(18, mixture))
    matrix(root / "union.queries.f32", np.vstack([mapped(root / f"{n}.queries.f32") for n in ("a", "b")]))


class Experiments:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg["output"]).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.production = cfg["mode"] == "production"
        self.native = Native(cfg["cli"], self.root/"raw", self.production, cfg["threads"])
        self.seed = cfg["seed"]
        self.capacity = cfg["read_size"] // 136 if self.production else cfg["capacity"]
        self.target = cfg["recall"]
        self.atlas = Path(cfg.get("atlas", self.root/"atlas.bin"))
        self.flat = Path(cfg.get("flat_atlas", self.root/"flat.bin"))
        self.grid = self.cfg.get("tau_grid", [.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, 1.0])

    def run_native(self, name, cmd, **params):
        flags = {"atlas": self.atlas, "capacity": self.capacity, "seed": self.seed,
                 "prepared": self.cfg.get("prepared", 0), **params}
        if cmd == "bench":
            flags = {"k": self.cfg["k"], "epsilon": self.cfg.get("rabitq_epsilon", 1.9),
                     "repetitions": self.cfg["repetitions"], **flags}
        return summarize(self.native.call(name, cmd, **flags))

    def timed(self, name, command, **params):
        if not self.production:
            return self.run_native(name,command,**params)
        scratch=Path(self.cfg["scratch"]).resolve(strict=True)
        replicas=[]
        for rep in range(self.cfg["repetitions"]):
            with tempfile.TemporaryDirectory(dir=scratch,prefix="graticule-bench-") as staging:
                opts={**params,"durable_dir":staging,"repetitions":1,"first_query":0}
                log=self.run_native(f"{name}-rep{rep}",command,**opts)
                if not meets_recall(log["recall"], self.target):
                    raise RuntimeError(f"{name} repetition {rep} missed the configured recall")
            if params.get("first_query"):
                settings={key:value for key,value in params.items() if not key.startswith("tune_")}
                for knob in ("tau","nprobe","ef_search"):
                    if knob in log:
                        settings[knob]=log[knob] if knob=="tau" else int(log[knob])
                with tempfile.TemporaryDirectory(dir=scratch,prefix="graticule-first-") as staging:
                    opts={**settings,"durable_dir":staging,"repetitions":1,"first_query":1}
                    first=self.run_native(f"{name}-first-rep{rep}",command,**opts)
                if not meets_recall(first["recall"],self.target):
                    raise RuntimeError(f"{name} first-query replay missed the configured recall")
                log["first_query_seconds"]=first["first_query_seconds"]
            replicas.append(log)
        measures=dict(repetition_metrics=replicas)
        for key in ("median_mean_ms","p50_ms","p99_ms","first_query_seconds",
                    "compact_seconds","hnsw_full_rebuild_seconds","bulk_build_seconds"):
            if all(key in r for r in replicas):
                values=np.array([r[key] for r in replicas])
                measures[key]=float(np.median(values))
                measures[key+"_rsd"]=float(np.std(values,ddof=1)/np.mean(values))
        measures["recall"]=float(np.mean([r["recall"] for r in replicas]))
        if all("hnsw_compacted_recall" in r for r in replicas):
            measures["hnsw_compacted_recall"]=float(np.mean([r["hnsw_compacted_recall"] for r in replicas]))
        if all(r["coverage"] is not None for r in replicas):
            measures["coverage"]=float(np.mean([r["coverage"] for r in replicas]))
        return measures

    def labels(self, name, data, query):
        directory = Path(self.cfg["truth_dir"]) if self.production else self.root
        file = directory / f"truth-{name}.txt"
        if not file.is_file():
            if self.production:
                raise FileNotFoundError(f"Stage 6 GPU ground truth is missing: {file}")
            ground_truth(data, query, file, k=100, device="synthetic-cpu", seed=self.seed)
        return file

    def make_test_atlases(self):
        for name, branch, depth, p, bits, rnd in (
            ("base", 8, 2, 4, 16, 0), ("flat", 64, 1, 0, 0, 0), ("random", 8, 2, 4, 16, 1)
        ):
            out = self.root / f"{name}.bin"
            self.run_native(f"fit-{name}", "fit", data=self.root/"reference.f32",
                            branch=branch, depth=depth, axes=p, chart_bits=bits, random_axes=rnd, out=out)
        ref, qs = mapped(self.root/"reference.f32"), mapped(self.root/"reference_queries.f32")
        examples, ratios = [], []
        rng = np.random.default_rng(self.seed)
        for i in range(12):
            filename = self.root/f"sim-{i}.f32"
            subset = rng.choice(len(ref)//2, 110 + 5 * i, replace=False)
            if i >= 8:
                subset += len(ref)//2
            matrix(filename, ref[subset])
            query = self.root/f"sim-{i}.queries.f32"
            matrix(query, qs[:16] if i < 8 else qs[16:])
            result = self.native.call(f"sim-{i}", "probe-examples", atlas=self.root/"base.bin",
                                      data=filename, query=query, capacity=self.capacity,
                                      k=self.cfg["k"], candidates=12)
            if i < 8:
                examples.extend(probe.groups(result))
            else:
                ratios.extend(probe.leaf_ratios(result))
        weights = probe.fit(examples, self.seed, width=12, epochs=4)
        path = self.root/"probe.txt"
        probe.export(weights, path, 12, 5, {})
        self.run_native("attach-uncalibrated", "attach", atlas=self.root/"base.bin", weights=path, out=self.atlas)
        observed = {}
        for tau in self.grid:
            values = []
            for i in range(8, 12):
                m = self.run_native(f"cal-{i}-{tau}", "bench", method="graticule", data=self.root/f"sim-{i}.f32",
                                    query=self.root/f"sim-{i}.queries.f32", tau=tau, repetitions=1)
                values.append(m["recall"])
            observed[tau] = float(np.mean(values))
        targets = [.80, .90, self.target, .99]
        thresholds = {r: min((t for t, observed_r in observed.items() if observed_r >= r), default=None) for r in targets}
        probe.export(weights, path, 12, 5, {r: t for r, t in thresholds.items() if t is not None})
        self.run_native("attach-final", "attach", atlas=self.root/"base.bin", weights=path, out=self.atlas)
        theta = sorted(ratios)[int(np.floor(.01*(len(ratios)-1)))] if ratios else 0
        put_json(self.root/"calibration.json", dict(estimand="synthetic only", search=observed,
                                                    thresholds=thresholds, eligible_ratios=ratios, theta=theta))
        return thresholds[self.target], theta

    def occupancy(self, name, data, ref):
        def frequencies(path):
            path = self.native.call(name+"-address-"+Path(path).stem, "address", atlas=self.atlas, data=path,
                                    prepared=self.cfg.get("prepared",0))
            counts = {}
            tree_bits = self.cfg.get("tree_bits", 15 if self.production else 6)
            with path.open() as file:
                for row in file:
                    if row.startswith("A"):
                        key = int(row.split()[2]) >> (64-tree_bits)
                        counts[key] = counts.get(key, 0) + 1
            return counts
        x, r = frequencies(data), frequencies(ref)
        a = np.array([x.get(i, 0) for i in sorted(x.keys() | r.keys())], dtype=np.float64)
        b = np.array([r.get(i, 0) for i in sorted(x.keys() | r.keys())], dtype=np.float64)
        total = a.sum()
        a /= total
        b /= b.sum()
        m = (a + b) / 2
        left, right = a > 0, b > 0
        jsd = (np.sum(a[left]*np.log2(a[left]/m[left])) + np.sum(b[right]*np.log2(b[right]/m[right])))/2
        return dict(jsd=float(jsd), occupied_leaf_fraction_for_90=float(
            (np.searchsorted(np.cumsum(sorted(x.values(), reverse=True)), .9*total)+1) / (2**self.cfg.get("tree_bits", 15 if self.production else 6))),
                    median_occupied_leaf=float(np.median(list(x.values()))))

    def transfer(self, row, theta, tau):
        name, data, query = (row[k] for k in ("name", "documents", "queries"))
        truth = self.labels(name, [data], query)
        core = dict(data=data, query=query, truth=truth, tune_budget=self.target)
        methods = {}
        for method in ("atlas", "private", "flat"):
            if method=="private" and row.get("canonical_only"):
                continue
            flags = {} if method != "flat" else {"atlas": self.flat}
            methods[method] = self.run_native(f"{name}-{method}", "bench", method=method, theta=theta, **core, **flags)
        k = int(methods["atlas"]["occupied_cells"])
        methods["normalizer"] = self.run_native(f"{name}-normalizer", "bench", method="normalizer", cells=k, **core)
        if "flat" in methods:
            occupied = int(methods["flat"]["occupied_cells"])
            methods["flat_matched"] = self.run_native(f"{name}-flat-matched", "bench", method="normalizer",
                                                       cells=occupied, **core)
        for method in ("own", "sign"):
            results = []
            for variant in range(5 if method == "sign" else 1):
                settings = {"seed": self.seed + variant, "cells": k, "match_cells": k}
                metric = self.run_native(f"{name}-{method}-{variant}", "bench", method=method, **settings, **core)
                results.append(metric)
            methods[method] = min(results, key=lambda m: m["scans"])
        if row.get("random_axes"):
            methods["random_axes"] = self.run_native(f"{name}-random-axes", "bench", method="atlas",
                                                      atlas=row["random_axes"], **core)
        if self.production and not row.get("canonical_only"):
            methods["probe_shared_hindsight"]=self.run_native(f"{name}-probe-shared-hindsight","bench",
                method="graticule",tau=1.0,**core)
            methods["probe_uniform_hindsight"]=methods["atlas"]
            methods["probe_local_hindsight"]=self.run_native(f"{name}-probe-local-hindsight","bench",
                method="graticule",atlas=row["local_probe_atlas"],tau=1.0,**core)
            methods["probe_shared_hindsight"]["scan_reduction_vs_uniform"] = (
                1-methods["probe_shared_hindsight"]["scans"]/methods["probe_uniform_hindsight"]["scans"])
            methods["probe_shared_hindsight"]["scan_overhead_vs_local"] = (
                methods["probe_shared_hindsight"]["scans"]/methods["probe_local_hindsight"]["scans"]-1)
        if tau is not None:
            methods["probe_fixed"] = self.run_native(f"{name}-probe-fixed", "bench", method="graticule",
                                                      data=data, query=query, truth=truth, tau=tau)
        for metrics in methods.values():
            if metrics["scans"] and methods["normalizer"]["scans"]:
                metrics["ratio_vs_k"] = metrics["scans"] / methods["normalizer"]["scans"]
        if "flat" in methods:
            methods["flat"]["ratio_vs_occupied"] = methods["flat"]["scans"] / methods["flat_matched"]["scans"]
            methods["flat"]["exceeds_k"] = methods["flat"]["occupied_cells"] > k
        return dict(k=k, methods=methods, **self.occupancy(name, data, row["reference"]))

    def runs(self, row, drift, tau):
        data, q = row["documents"], row["queries"]
        truth = self.labels(row["name"] if self.production else "runs", [data], q)
        methods = {}
        c = dict(data=data, query=q, truth=truth)
        cover = self.run_native("runs-cover", "bench", method="atlas", **c)
        k = int(cover["occupied_cells"])
        for runs in self.cfg["runs"]:
            shared = dict(runs=runs, compact=int(runs==32), shared_runs=1)
            base = dict(**c, **shared, first_query=int(runs==1))
            methods[str(runs)] = {
                "graticule": self.timed(f"runs-{runs}-graticule", "bench", method="graticule", tau=tau,
                    tune_tau_grid=" ".join(map(str,self.grid)) if self.production else None, tau_target=self.target,
                    durable_dir=self.root/f"runs-{runs}-graticule", **base),
                "flat": self.timed(f"runs-{runs}-flat", "bench",
                    method="graticule" if self.production else "flat",
                    atlas=self.cfg["flat_probe_atlas"] if self.production else self.flat,
                    tune_tau_grid=" ".join(map(str,self.grid)) if self.production else None, tau_target=self.target,
                    tune_nprobe=None if self.production else self.target,
                    durable_dir=self.root/f"runs-{runs}-flat", **base),
                "global": self.timed(f"runs-{runs}-global", "bench", method="superkmeans", cells=k, tune_nprobe=self.target,
                    durable_dir=self.root/f"runs-{runs}-global", **base),
                "ivf_per_run": self.timed(f"runs-{runs}-ivf-local", "bench", method="ivf-per-run",
                    cells=row.get("nlist", {}).get(str(runs), min(k, len(mapped(data))//runs)), tune_nprobe=self.target, **base),
            }
            if self.production:
                graph = row["hnsw_validated"][str(runs)]
                methods[str(runs)]["hnsw"] = self.timed(f"runs-{runs}-hnsw", "bench", method="hnsw", tune_ef=self.target, **graph,
                    durable_dir=self.root/f"runs-{runs}-hnsw", **base)
            else:
                methods[str(runs)]["synthetic_exact_control"] = self.run_native(f"runs-{runs}-fixture", "bench", method="synthetic-exact", **c)
        b = drift["documents"]
        db = dict(data=data, other=b, query=drift["queries"], truth=self.labels("union-b" if self.production else "drift", [data,b], drift["queries"]),
                  tune_budget=self.target)
        methods["drift"] = {}
        for method, extra in (("atlas", {}), ("flat", {"atlas": self.flat}),
                              ("superkmeans", {"cells": k, "train_data":data})):
            methods["drift"][method] = self.run_native("drift-"+method, "bench", method=method, **db, **extra)
        union_k=int(methods["drift"]["atlas"]["occupied_cells"])
        methods["drift"]["normalizer"]=self.run_native("drift-normalizer","bench",method="normalizer",cells=union_k,**db)
        for metrics in methods["drift"].values():
            metrics["ratio_vs_union"]=metrics["scans"]/methods["drift"]["normalizer"]["scans"]
        methods["drift"]["graticule"]=methods["drift"]["atlas"]
        methods["drift"]["global"]=methods["drift"]["superkmeans"]
        if self.production:
            import subprocess
            from .common import read_run
            bridge=self.cfg["quake_bridge"]
            maintenance=[]
            for rep in range(self.cfg["repetitions"]):
                export=self.root/f"quake-partitions-{rep}.tsv"
                raw=self.root/f"raw/quake-maintenance-{rep}.tsv"
                command=[bridge,str(data),str(b),row["validation_queries"],str(k),
                         str(min(k,row["quake_nprobe"])),str(export)]
                put_json(raw.with_suffix(".command.json"),command)
                with raw.open("w") as output, raw.with_suffix(".stderr").open("w") as error:
                    subprocess.run(command,stdout=output,stderr=error,check=True)
                maintenance.append(read_run(raw)[0])
                if rep==0:
                    qres=self.run_native("drift-quake","bench",method="external-partition",partition_file=export,**db)
                export.unlink()
            qres["ratio_vs_union"]=qres["scans"]/methods["drift"]["normalizer"]["scans"]
            times=[entry["maintenance_seconds"] for entry in maintenance]
            qres["maintenance_seconds"]=float(np.median(times))
            qres["maintenance_seconds_rsd"]=float(np.std(times,ddof=1)/np.mean(times))
            qres["maintenance_repetitions"]=maintenance
            put_json(self.root/"quake.json",qres)
            methods["drift"]["quake"]=qres
        return methods

    def interchange(self, a, b, tau):
        numbers = [len(mapped(item["documents"])) for item in (a, b)]
        hash_ = digest(self.atlas)
        paths = [Path(item.get("writer_runs", self.root/f"writer-{i}")) for i,item in enumerate((a,b))]
        offsets = [0, numbers[0]]
        for i,(item,path,offset) in enumerate(zip((a,b),paths,offsets)):
            if self.production and not (path/"manifest").is_file():
                raise RuntimeError("production interchange requires manifests from both writers")
            if not self.production and not (path/"manifest").exists():
                self.run_native(f"writer-{i}", "write", data=item["documents"], offset=offset, out=path,
                                atlas_hash=hash_, runs=2, scalar=int(i==1))
        check = [self.run_native(f"writer-check-{i}", "check", data=item["documents"], offset=offset,
                                 runs=path, atlas_hash=hash_)
                 for i,(item,path,offset) in enumerate(zip((a,b),paths,offsets))]
        if self.production:
            pooled = Path(self.cfg["truth_dir"])/"union-pooled.f32"
        else:
            pooled = self.root/"pooled.f32"
            matrix(pooled, np.vstack([mapped(i["queries"]) for i in (a,b)]))
        qpaths = {"a": a["queries"], "b": b["queries"], "pooled": pooled}
        inputs = {"data": a["documents"], "other": b["documents"], "other_offset": offsets[1]}
        common = dict(**inputs,k=self.cfg["k"],atlas_hash=hash_,runs=paths[0],other_runs=paths[1],
                      os_io=int(self.production),disjoint=1,epsilon=self.cfg.get("rabitq_epsilon",1.9))
        if self.production:
            calibration=self.run_native("union-tune-pooled","open",query=pooled,
                truth=self.labels("union-pooled",[a["documents"],b["documents"]],pooled),
                tune_tau_grid=" ".join(map(str,self.grid)),tau_target=self.target,**common)
            tau=calibration["tau"]
        open_results={}
        for name,query in qpaths.items():
            truth=self.labels("union-"+name,[a["documents"],b["documents"]],query)
            if not self.production:
                open_results[name]=self.run_native(f"union-{name}","open",query=query,truth=truth,tau=tau,**common)
                continue
            results=[self.run_native(f"union-{name}-rep{rep}","open",query=query,truth=truth,tau=tau,**common)
                     for rep in range(self.cfg["repetitions"])]
            entry=dict(results[0],tau=tau,repetition_metrics=results)
            for key in ("union_open_seconds","query_initialization_seconds","median_mean_ms","p50_ms","p99_ms"):
                values=[row[key] for row in results]
                entry[key]=float(np.median(values))
                entry[key+"_rsd"]=float(np.std(values,ddof=1)/np.mean(values))
            entry["io_write_bytes"]=max(row["io_write_bytes"] for row in results)
            open_results[name]=entry
        core = dict(**inputs, query=pooled, truth=self.labels("union-pooled",[a["documents"],b["documents"]],pooled))
        dual = self.run_native("union-dual", "bench", method="dual-global", cells=int(a.get("global_cells", 8)),
                               other_cells=b.get("global_cells", 8), tune_joint=self.target, **core)
        united = self.run_native("union-retrain", "bench", method="superkmeans",
                                 cells=int(open_results["pooled"]["cover_cells"]), tune_nprobe=self.target, **core)
        return dict(writer_checks=check, union=open_results, dual_global=dual, retrained_union=united)


def execute(cfg, selection):
    ex = Experiments(cfg)
    put_json(ex.root/"environment.json", environment(ex.native.cli))
    put_json(ex.root/"config.json", cfg)
    if ex.production:
        if not ex.atlas.is_file() or not ex.flat.is_file():
            raise RuntimeError("production requires completed atlas and probe artifacts")
        tau,theta = cfg["tau"],cfg["theta"]
        rows = cfg["collections"]
    else:
        synthetic(ex.root, ex.seed)
        for p in ex.root.glob("*.f32"):
            if p.stem not in {"a","b","a.queries","b.queries","reference","reference_queries","union.queries"}:
                continue
            temp=p.with_suffix(".normalized")
            ex.native.call("normalize-"+p.stem,"normalize",data=p,out=temp)
            temp.replace(p)
        ex.cfg["prepared"]=1
        tau,theta = ex.make_test_atlases()
        rows = [dict(name=name, documents=str(ex.root/f"{name}.f32"),
                     queries=str(ex.root/f"{name}.queries.f32"), reference=str(ex.root/"reference.f32"),
                     random_axes=str(ex.root/"random.bin") if name=="b" else None) for name in ("a","b")]
        if tau is None:
            raise RuntimeError("synthetic fixture did not calibrate to its configured target")
    first,second = rows[0], next((r for r in rows if r["name"] == "bioasq"), rows[1])
    for stage in selection:
        if stage == "transfer":
            result = {r["name"]:ex.transfer(r,theta,tau) for r in rows}
        elif stage == "runs":
            result = ex.runs(first,second,tau)
        elif stage == "interchange":
            result = ex.interchange(first,second,tau)
        put_json(ex.root/f"{stage}.json", result)
        print(f"{stage}: {ex.root/f'{stage}.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--stages", nargs="+", choices=["transfer","runs","interchange"],
                        default=["transfer","runs","interchange"])
    args=parser.parse_args()
    execute(json.loads(Path(args.config).read_text()),args.stages)
