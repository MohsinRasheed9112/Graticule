import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from .common import put_json


def instance_store(scratch, sysfs=Path("/sys/dev/block")):
    scratch = Path(scratch).resolve(strict=True)
    if not scratch.is_dir():
        raise ValueError("expected a mounted scratch directory")
    mount = subprocess.run(
        ["findmnt", "--json", "--output", "TARGET,SOURCE,MAJ:MIN,FSTYPE", "--target", str(scratch)],
        text=True, capture_output=True, check=True,
    )
    filesystem, = json.loads(mount.stdout)["filesystems"]
    number = filesystem["maj:min"]
    if not re.fullmatch(r"[0-9]+:[0-9]+", number):
        raise ValueError("scratch mount does not identify a block device")

    def devices(node):
        node = node.resolve(strict=True)
        if (node / "partition").exists():
            node = node.parent
        slaves = node / "slaves"
        if slaves.is_dir() and (children := sorted(slaves.iterdir())):
            return {dev for child in children for dev in devices(child)}
        return {node}

    disks = []
    for disk in sorted(devices(sysfs / number)):
        model_path = disk / "device" / "model"
        model = model_path.read_text().strip() if model_path.is_file() else ""
        if model != "Amazon EC2 NVMe Instance Storage" or not re.fullmatch(r"nvme[0-9]+n[0-9]+", disk.name):
            raise ValueError(f"scratch {scratch} uses {disk.name} ({model or 'unknown model'}); expected EC2 instance store")
        disks.append({"name": disk.name, "model": model})
    return {"path": str(scratch), "mount": filesystem, "devices": disks}


def fio(config, scratch, output, executable="fio"):
    scratch=Path(scratch).resolve(strict=True)
    storage=instance_store(scratch)
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    put_json(output/"storage.json",storage)
    observed=[]
    with tempfile.TemporaryDirectory(dir=scratch,prefix="graticule-fio-") as tmp:
        data=Path(tmp)/"read-fixture.bin"
        common=[executable,"--filename="+str(data),"--direct=1","--ioengine=libaio",
                "--size="+str(config["size_bytes"]),"--group_reporting=1","--output-format=json"]
        setup=[*common,"--name=prepare","--rw=write","--iodepth=16","--bs=1m","--end_fsync=1",
               "--output="+str(output/"prepare.json")]
        subprocess.run(setup,check=True)
        for size in config["block_bytes"]:
            bandwidth=[]
            for rep in range(config["repetitions"]):
                raw=output/f"bs-{size}-{rep}.json"
                command=[*common,"--name=measure","--rw=randread","--readonly","--time_based=1",
                    "--runtime="+str(config["seconds"]),"--ramp_time="+str(config["ramp_seconds"]),
                    "--iodepth="+str(config["queue_depth"]),"--bs="+str(size),
                    "--randseed="+str(config["seed"]+rep),"--output="+str(raw)]
                subprocess.run(command,check=True)
                rec=json.loads(raw.read_text())
                stats=rec["jobs"][0]
                if stats["error"] or not stats["read"]["bw_bytes"]:
                    raise RuntimeError(f"invalid fio job {raw}")
                bandwidth.append(stats["read"]["bw_bytes"])
            observed.append({"block_bytes":size,"median_bytes_per_second":float(np.median(bandwidth)),
                "repetitions":bandwidth,"relative_sd":float(np.std(bandwidth,ddof=1)/np.mean(bandwidth))})
    peak=max(row["median_bytes_per_second"] for row in observed)
    selected=min(row["block_bytes"] for row in observed if row["median_bytes_per_second"]>=config["peak_fraction"]*peak)
    result={"smallest_read_bytes":selected,"peak_bytes_per_second":peak,
            "paper_default_bytes":config["paper_default_bytes"],
            "agrees_with_paper_default":selected==config["paper_default_bytes"],"curve":observed}
    put_json(output/"M5.json",result)
    return result


def quartiles(samples_by_leaf, replicates, seed):
    rng=np.random.default_rng(seed)
    for leaf, x in samples_by_leaf:
        if len(x)<4:
            continue
        p=np.quantile(x,[.25,.5,.75],axis=0)
        sampled=np.empty((replicates,*p.shape))
        for j in range(replicates):
            sampled[j]=np.quantile(x[rng.integers(0,len(x),len(x))],[.25,.5,.75],axis=0)
        sd=np.std(sampled,axis=0,ddof=1)
        for cut in range(3):
            for axis in range(x.shape[1]):
                v=p[cut,axis]
                yield dict(leaf=leaf,cut=[.25,.5,.75][cut],axis=axis,reference_count=len(x),
                           quantile=float(v),bootstrap_sd=float(sd[cut,axis]),
                           relative_se=float(sd[cut,axis]/abs(v)) if v else None)


def code_capacity(config, read_bytes):
    d=config["bge_dimension"]
    code_bytes=(d*config["bits"]+7)//8+config["correction_factors"]*config["bytes_per_factor"]
    return {"read_bytes":read_bytes,"code_bytes":code_bytes,"capacity":read_bytes//code_bytes}


def digest_reports(out, summaries):
    rows=sorted(summaries.items(), key=lambda x:x[1]["jsd"])
    pairs=[{"collection":name,"jsd":value["jsd"],"ratio":value["methods"]["atlas"]["ratio_vs_k"]}
           for name,value in rows]
    values=[p["ratio"] for p in pairs]
    pair_count=len(pairs)*(len(pairs)-1)//2
    put_json(out,{"rows":pairs,"nondecreasing":all(x<=y for x,y in zip(values,values[1:])),
        "concordant":sum(a["jsd"]<b["jsd"] and a["ratio"]<b["ratio"]
                         for i,a in enumerate(pairs) for b in pairs[i+1:]),"pair_count":pair_count})
