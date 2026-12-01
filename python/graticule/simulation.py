"""Synthetic collections sampled from a reference corpus for atlas-only calibration."""
from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np

from . import probe
from .common import mapped, matrix, put_json
from .ground_truth import ground_truth


@dataclass
class Simulator:
    reference: np.ndarray
    questions: np.ndarray
    addresses: np.ndarray
    nearest: np.ndarray
    cfg: dict
    heldout: bool
    tree_width: int

    def __iter__(self):
        rng=np.random.default_rng(np.random.SeedSequence([self.cfg["seed"],int(self.heldout)]))
        query_idx = np.arange(len(self.questions))[int(self.heldout)::2]
        index=np.arange(len(self.reference))
        offsets={}
        for depth in (1,2):
            mask=(self.addresses>>(64-self.tree_width*depth)).astype(np.int64)
            order=np.argsort(mask,kind="stable")
            unique, starts=np.unique(mask[order],return_index=True)
            offsets[depth]=[rows for rows in np.split(order,starts[1:]) if len(rows)]
        count=self.cfg["heldout_collections"] if self.heldout else self.cfg["train_collections"]
        lo,hi=self.cfg["k_range"]
        for job in range(count):
            minimum=self.cfg["min_collection_size"]
            num=min(len(index),round(np.exp(rng.uniform(np.log(minimum),np.log(len(index))))))
            k=int(rng.integers(lo,hi+1))
            family=(job%3)
            if not family:
                subset=rng.choice(index,num,replace=False)
            else:
                bounds=self.cfg["top_mixture_count" if family==1 else "second_mixture_count"]
                subtrees=offsets[family]
                how_many=min(len(subtrees),rng.integers(bounds[0],bounds[1]+1))
                choice=rng.choice(len(subtrees),how_many,replace=False)
                region=np.concatenate([subtrees[i] for i in choice])
                regional_count=round(num*(1-rng.uniform(0,self.cfg["background_max"])))
                local=rng.choice(region,regional_count,replace=regional_count>len(region))
                legal=np.setdiff1d(index,local,assume_unique=True)
                subset=np.concatenate([local,rng.choice(legal,num-len(local),replace=False)])
            subset.sort()
            related=np.isin(self.nearest[query_idx],subset)
            preferred=query_idx[~related if rng.random()<self.cfg["unrelated_probability"] else related]
            if not len(preferred):
                # An all-reference collection cannot have an unrelated query.
                # The available related query is logged separately in the run plan.
                choice=np.flatnonzero(related)
                if len(choice)==0:
                    raise ValueError(f"no eligible related query for simulated collection {job}")
                if not related.any() or not (~related).any():
                    preferred=query_idx[choice]
                else:
                    raise AssertionError("unexpected empty simulated query pool")
            j=rng.choice(preferred)
            yield job, self.reference[subset], self.questions[j:j+1], k


def labels(native, atlas, refs, queries, addresses, nearest, cfg, root, capacity, candidate_k,
           heldout=False, production=True, width=5):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    sims=Simulator(mapped(refs),mapped(queries),addresses,nearest,cfg,heldout,width)
    examples,ratios=[],[]
    for job, data, q, k in sims:
        name=f"{'validation' if heldout else 'train'}-{candidate_k}-{job}"
        existing=native.logs/f"{name}.tsv"
        checkpoint=existing.with_suffix(".complete")
        if checkpoint.is_file():
            raw=existing
        else:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                tmp=Path(tmp)
                matrix(tmp/"d.f32",data);matrix(tmp/"q.f32",q)
                ground_truth([tmp/"d.f32"],tmp/"q.f32",tmp/"truth",k=k,
                             device="cuda" if production else "synthetic-cpu",seed=cfg["seed"])
                raw=native.call(name,"probe-examples",atlas=atlas,data=tmp/"d.f32",query=tmp/"q.f32",
                                truth=tmp/"truth",capacity=capacity,k=k,candidates=candidate_k)
            checkpoint.touch(exist_ok=False)
        examples.extend(probe.groups(raw))
        ratios.extend(probe.leaf_ratios(raw))
    return examples,ratios


def address_values(path):
    with open(path) as source:
        return np.fromiter((int(row.split()[2]) for row in source if row.startswith("A\t")),dtype=np.uint64)


def fit_probe(native, atlas, refs, queries, cfg, root, capacity, grid, targets, production=True, tree_width=5, loss_counts=None, sampler_atlas=None, fit_theta=True):
    root=Path(root)
    r=address_values(native.call("reference-addresses","address",atlas=sampler_atlas or atlas,data=refs))
    target=root/"reference-query-neighbor.txt"
    if not target.exists():
        ground_truth([refs],queries,target,k=1,device="cuda" if production else "synthetic-cpu",seed=cfg["seed"])
    nearest=np.loadtxt(target,dtype=np.int64,ndmin=1)
    tests={}
    best=None
    for k_cells in cfg["candidate_grid"]:
        train,_=labels(native,atlas,refs,queries,r,nearest,cfg,root,capacity,k_cells,production=production,width=tree_width)
        heldout,ratios=labels(native,atlas,refs,queries,r,nearest,cfg,root,capacity,k_cells,True,production,tree_width)
        weights=probe.fit(train,cfg["seed"],width=cfg["width"])
        loss=probe.validation_loss(weights,heldout)
        tests[k_cells]=loss
        if best is None or loss<best[0]:
            best=loss,k_cells,weights,ratios
    _,chosen,weights,ratios=best
    if loss_counts:
        expanded=dict(cfg,train_collections=max(loss_counts))
        all_train,_=labels(native,atlas,refs,queries,r,nearest,expanded,root,capacity,chosen,production=production,width=tree_width)
        validation,_=labels(native,atlas,refs,queries,r,nearest,cfg,root,capacity,chosen,True,production,tree_width)
        losses={}
        for count in loss_counts:
            curve_weights=probe.fit(all_train[:count],cfg["seed"],width=cfg["width"])
            curve_loss=probe.validation_loss(curve_weights,validation)
            losses[count]=curve_loss
        put_json(root/"M8.json",{"candidate_count":chosen,"mean_validation_loss":losses})

    if not ratios and fit_theta:
        raise ValueError("theta requires eligible validation leaves")
    theta=float(np.sort(ratios)[int(np.floor(.01*(len(ratios)-1)))]) if fit_theta else None
    text=root/"probe.weights"
    draft=root/"uncalibrated.bin"
    probe.export(weights,text,chosen,cfg["expansion_cap"],{})
    native.call("attach-draft","attach",atlas=atlas,weights=text,out=draft)
    observations={t:[] for t in grid}
    simulator=Simulator(mapped(refs),mapped(queries),r,nearest,cfg,True,tree_width)
    from .common import summarize
    for job,data,q,k in simulator:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            tmp=Path(tmp)
            matrix(tmp/"d.f32",data);matrix(tmp/"q.f32",q)
            ground_truth([tmp/"d.f32"],tmp/"q.f32",tmp/"truth",k=k,
                         device="cuda" if production else "synthetic-cpu",seed=cfg["seed"])
            for t in grid:
                raw=native.call(f"cal-{job}-{t}","bench",atlas=draft,method="graticule",
                    data=tmp/"d.f32",query=tmp/"q.f32",truth=tmp/"truth",capacity=capacity,tau=t,k=k,epsilon=1.9)
                observations[t].append(summarize(raw)["recall"])
    mean={t:float(np.mean(values)) for t,values in observations.items()}
    tau={r:min((t for t,val in mean.items() if val>=r),default=None) for r in targets}
    put_json(root/"calibration.json",dict(theta=theta,candidates=chosen,loss_by_candidates=tests,
        tau=tau,threshold_curve=mean,eligible_ratios=ratios))
    if tau.get(.95) is None:
        raise ValueError("held-out simulated collections did not reach the primary target")
    probe.export(weights,text,chosen,cfg["expansion_cap"],{r:t for r,t in tau.items() if t is not None})
    native.call("attach-final","attach",atlas=atlas,weights=text,out=root/"atlas.bin")
    return chosen


def sweep_axes(native, profiles, refs, queries, cfg, root, capacity, target):
    """Measure each candidate chart on identical held-out simulated collections."""
    from .common import summarize
    root=Path(root)
    base=next(iter(profiles.values()))
    r=address_values(native.call("m2-reference-addresses","address",atlas=base,data=refs))
    near=root/"m2-nearest.txt"
    if not near.exists():
        ground_truth([refs],queries,near,k=1,seed=cfg["seed"])
    nearest=np.loadtxt(near,dtype=np.int64,ndmin=1)
    selected=dict(cfg, heldout_collections=cfg["axes_validation_collections"])
    sim=Simulator(mapped(refs),mapped(queries),r,nearest,selected,True,5)
    sizes={key:[] for key in profiles}
    artifacts=[]
    for job, data,q,k in sim:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            tmp=Path(tmp)
            matrix(tmp/"d.f32",data)
            matrix(tmp/"q.f32",q)
            ground_truth([tmp/"d.f32"],tmp/"q.f32",tmp/"truth",k=10,seed=cfg["seed"])
            for axes, atlas in profiles.items():
                path=native.call(f"m2-{axes}-{job}","bench",atlas=atlas,
                    data=tmp/"d.f32",query=tmp/"q.f32",truth=tmp/"truth",
                    capacity=capacity,method="atlas",k=10,epsilon=1.9,tune_budget=target)
                sizes[axes].append(summarize(path)["scans"])
                artifacts.append(str(path))
    means={axes:float(np.mean(scan)) for axes,scan in sizes.items()}
    return {"selected_axes":min(means,key=lambda axes:(means[axes],axes)),
            "mean_scans":means,"raw_logs":artifacts,
            "query_policy":"per simulated collection hindsight sweep at k=10"}
