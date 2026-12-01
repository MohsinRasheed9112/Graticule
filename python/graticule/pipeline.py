"""Run one production stage per call with a persistent checkpoint and command logs."""
import argparse
from itertools import groupby
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import tempfile

import numpy as np

from .aws_ops import instance_identity
from .common import Native, digest, environment, mapped, put_json
from .datasets import lines, prepare, write_jsonl
from .local_probe import train_local_probe
from .experiments import execute
from .ground_truth import ground_truth, pool_ground_truth
from .image_reference import image_reference
from .measurements import code_capacity, digest_reports, fio, instance_store, quartiles
from .prepare import encode_model, generate_questions, text_reference
from .simulation import fit_probe, sweep_axes
from .validation import validate


def read(path):
    return json.loads(Path(path).read_text())


class Stages:
    def __init__(self, cli, root, datasets, scratch, aws_config):
        self.cli=Path(cli).resolve(strict=True)
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.data=Path(datasets).resolve()
        self.scratch=Path(scratch)
        self.aws=read(aws_config)
        self.spec=read("configs/atlases.json")
        self.exp=read("configs/experiments.json")
        self.measure=read("configs/measurements.json")

    def roots(self):
        return [(k,self.root/"atlases"/k,v) for k,v in self.spec["models"].items()]

    def native(self, path, count=32):
        return Native(self.cli,path/"raw",production=True,threads=count)

    def dataset(self, name, part):
        return self.root/"collections"/name/f"{part}.jsonl"

    def benchmark_setting(self, key, observed, default):
        # A measured operating point that differs from the configured default
        # is used only after it is confirmed in <root>/accept-<key>.json.
        if observed!=default:
            p=self.root/f"accept-{key}.json"
            if not p.exists() or read(p).get("value")!=observed:
                raise RuntimeError(f"{key} yielded {observed}; confirm it in accept-{key}.json with {{\"value\": {observed}}} to proceed")
        return observed

    def read_size(self):
        return self.benchmark_setting("M5",read(self.root/"fio/M5.json")["smallest_read_bytes"],
                                      self.measure["M5"]["paper_default_bytes"])

    def stage1(self):
        if platform.system()!="Linux" or platform.machine()!="x86_64":
            raise RuntimeError("M5 must run on the specified x86 Linux host")
        identity=instance_identity()
        settings=self.aws["instances"]["x86"]
        host=environment(self.cli)
        cpu=subprocess.run(["lscpu","-J"],capture_output=True,check=True,text=True)
        fields={r["field"].rstrip(":"):str(r["data"]).strip() for r in json.loads(cpu.stdout)["lscpu"]}
        evidence={**host,"ec2":identity,"cpu_topology":fields}
        put_json(self.root/"environment-x86.json",evidence)
        expected={"instanceType":settings["type"],"region":self.aws["region"],
                  "architecture":settings["architecture"],"imageId":settings["ami"]}
        for key,value in expected.items():
            if value is not None and identity[key]!=value:
                raise ValueError(f"EC2 {key}: observed {identity[key]}, expected {value}")
        if self.aws["kernel"] and host["kernel"]!=self.aws["kernel"]:
            raise ValueError(f"kernel {host['kernel']} differs from {self.aws['kernel']}")
        topology={"Socket(s)":"2","Core(s) per socket":"32","Thread(s) per core":"2","CPU(s)":"128"}
        if any(fields.get(key)!=value for key,value in topology.items()):
            raise ValueError("host does not expose two sockets of 32 physical cores and 128 vCPUs")
        put_json(self.root/"environment-x86.json",{**evidence,"scratch":instance_store(self.scratch)})
        fio(self.measure["M5"],self.scratch,self.root/"fio")

    def stage2(self):
        outputs=prepare(read(self.data),self.root/"collections")
        put_json(self.root/"datasets.json",outputs)

    def stage3(self):
        common=self.root/"reference"
        common.mkdir(exist_ok=True)
        text=common/"c4.jsonl"
        query=common/"questions.jsonl"
        if not text.exists():
            text_reference(self.spec["reference_text"],[self.dataset(d,"corpus") for d in
                           ("msmarco","nq","bioasq","miracl-ja")],text)
        if not query.exists():
            generate_questions(self.spec["questions"],text,query)
        for name,path,model in self.roots():
            path.mkdir(parents=True,exist_ok=True)
            if name=="clip":
                source=image_reference(self.spec["reference_image"],model,self.dataset("yfcc","corpus"),common/"image")
                qs=source
            else:
                source=text
                qs=query
            put_json(path/"reference-info.json",{"corpus":str(source),"sha256":digest(source)})
            for destination,src,role in (("reference.f32",source,"document"),("reference-queries.f32",qs,"query")):
                out=path/destination
                if not out.exists():
                    encode_model(model,src,out,role)
        put_json(self.root/"M9.json",dict(text=read(str(text)+".dedup.json"), image=read(common/"image/dedup.json")))

    def fit_geometry(self, n, dst, model, path, geometry, random=0):
        n.call(dst.stem,"fit",data=path/"reference.f32",out=dst,
               branch=geometry["branch"],depth=geometry["depth"],axes=geometry["axes"],
               chart_bits=geometry["chart_bits"],seed=self.spec["seed"], random_axes=random,
               model=model["id"],revision=model["revision"],
               preprocessing=json.dumps(model,sort_keys=True),reference_hash=read(path/"reference-info.json")["sha256"])

    def stage4(self):
        block=self.read_size()
        tree=self.spec["tree"]
        code=code_capacity(self.measure["M4"],block)
        put_json(self.root/"M4.json",code)
        summaries={}
        for name,path,model in self.roots():
            n=self.native(path,64)
            decision=path/"M2.json"
            grid=self.measure["M2"]["axes"]
            if not decision.exists():
                candidates={}
                for axes in grid:
                    child=path/f"sweep-p{axes}.bin"
                    if not child.exists():
                        self.fit_geometry(n,child,model,path,{**tree,"axes":axes})
                    candidates[axes]=child
                m2=sweep_axes(n,candidates,path/"reference.f32",path/"reference-queries.f32",
                    self.spec["probe"],path,code["capacity"],self.measure["M2"]["recall"])
                put_json(decision,{**m2,"paper_axes":tree["axes"]})
            entry=read(decision)
            if entry.get("paper_axes")!=tree["axes"] or entry.get("selected_axes") not in grid or not entry.get("raw_logs"):
                raise ValueError(f"invalid M2 evidence in {decision}")
            axes=self.benchmark_setting("M2-"+name,entry["selected_axes"],tree["axes"])
            for variant in ("base","flat","random"):
                dst=path/f"{variant}.bin"
                if variant=="random" and name!="bge":
                    continue
                if not dst.exists():
                    self.fit_geometry(n,dst,model,path,self.spec["flat"] if variant=="flat" else {**tree,"axes":axes},
                                      int(variant=="random"))
            geometry={**tree,"axes":0,"chart_bits":0,"depth":4}
            f=path/"depth-4.bin"
            if not f.exists():
                self.fit_geometry(n,f,model,path,geometry)
            from .common import summarize
            m1={"depth_3":summarize(n.logs/"base.tsv"),"depth_4":summarize(n.logs/"depth-4.tsv")}
            put_json(path/"M1.json",m1)
            raw=n.call("chart-coordinates","chart-coordinates",atlas=path/"base.bin",data=path/"reference.f32")
            result=path/"M3.jsonl"
            with raw.open() as f,result.open("w") as out:
                records=(line.split()[1:] for line in f if line.startswith("C\t"))
                groups=((int(leaf),np.array([list(map(float,r[1:])) for r in vals]))
                        for leaf,vals in groupby(records,key=lambda row:row[0]))
                config=self.measure["M3"]
                for row in quartiles(groups,config["bootstrap_replicates"],config["seed"]):
                    out.write(json.dumps(row)+"\n")
            summaries[name]={"M1":m1,"M3":str(result),"atlas_before_probe_bytes":(path/"base.bin").stat().st_size}
        put_json(self.root/"atlas-metrics.json",summaries)

    def stage5(self):
        capacity=code_capacity(self.measure["M4"],self.read_size())["capacity"]
        result={}
        for name,path,model in self.roots():
            if not (path/"atlas.bin").exists():
                n=self.native(path,64)
                fit_probe(n,path/"base.bin",path/"reference.f32",path/"reference-queries.f32",
                        self.spec["probe"],path,capacity,self.exp["tau_grid"],[.8,.9,.95,.99],loss_counts=self.measure["M8"]["train_counts"])
            if name=="bge":
                flat=path/"flat-probe"
                flat.mkdir(exist_ok=True)
                if not (flat/"atlas.bin").exists():
                    fit_probe(self.native(flat,64),path/"flat.bin",path/"reference.f32",
                        path/"reference-queries.f32",self.spec["probe"],flat,capacity,
                        self.exp["tau_grid"],[.8,.9,.95,.99],sampler_atlas=path/"base.bin",fit_theta=False)
            r=read(path/"calibration.json")
            result[name]={"atlas_bytes":(path/"atlas.bin").stat().st_size,"theta":r["theta"]}
        put_json(self.root/"probe-metrics.json",result)
        put_json(self.root/"M8.json",{name:read(path/"M8.json") for name,path,_ in self.roots()})
        costs={}
        for name,path,_ in self.roots():
            from .common import summarize
            costs[name]={"atlas_bytes":(path/"atlas.bin").stat().st_size,
                "fit_process_wall_seconds":summarize(path/"raw/base.tsv")["atlas_fit_seconds"],
                "reference_embedding_wall_seconds":read(path/"reference.f32.metadata.json")["seconds"],
                "query_embedding_wall_seconds":read(path/"reference-queries.f32.metadata.json")["seconds"]}
        put_json(self.root/"M7.json",{"stage_wall_times":costs,
            "question_generation_wall_seconds":read(self.root/"reference/questions.jsonl.metadata.json")["seconds"],
            "device_hours_status":"requires verified per-device allocation and utilization logs"})

    def encode_test_vectors(self, model, source, target, role):
        metadata=Path(str(target)+".metadata.json")
        if target.is_file() and metadata.is_file():
            return
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            raw=Path(tmp)/"raw.f32"
            normalized=Path(tmp)/"normalized.f32"
            encode_model(model,source,raw,role)
            self.native(target.parent).call("normalize-"+target.stem,"normalize",data=raw,out=normalized)
            put_json(metadata,{**read(str(raw)+".metadata.json"),"canonical_sha256":digest(normalized)})
            normalized.replace(target)

    def test_labels(self, path, name, docs, query):
        out=path/"labels"/f"truth-{name}.txt"
        out.parent.mkdir(exist_ok=True)
        if not out.is_file() or not Path(str(out)+".fp64-check.json").is_file():
            ground_truth(docs,query,out,seed=self.exp["seed"])
        return out

    def stage6(self):
        counts=read(self.root/"datasets.json")
        for name,path,model in self.roots():
            calibration=read(path/"calibration.json")
            for collection in self.exp["transfer"][name]:
                output=path/collection
                output.mkdir(exist_ok=True)
                docs,qs=output/"documents.f32",output/"queries.f32"
                self.encode_test_vectors(model,self.dataset(collection,"corpus"),docs,"document")
                self.encode_test_vectors(model,self.dataset(collection,"queries"),qs,"query")
                if len(mapped(docs))!=counts[collection]["documents"]:
                    raise ValueError("embedding row count changed")
                self.test_labels(path,collection,[docs],qs)
                if name!="e5":
                    self.build_local_probe(name,collection,path,output,calibration)
            if name!="bge":
                continue
            a,b=(path/collection for collection in ("msmarco","bioasq"))
            first,second=a/"documents.f32",b/"documents.f32"
            aq,bq=a/"queries.f32",b/"queries.f32"
            validation=path/"labels"/"validation.f32"
            self.encode_test_vectors(model,self.dataset("msmarco","validation_pool"),validation,"query")
            self.test_labels(path,"validation",[first],validation)
            union_a=self.test_labels(path,"union-a",[first,second],aq)
            union_b=self.test_labels(path,"union-b",[first,second],bq)
            pooled=path/"labels"/"union-pooled.f32"
            pooled_truth=path/"labels"/"truth-union-pooled.txt"
            if not pooled.is_file() or not pooled_truth.is_file():
                pool_ground_truth(aq,bq,union_a,union_b,pooled,pooled_truth)

    def build_local_probe(self, model, name, path, c, calibration):
        final=c/"local-probe-atlas.bin"
        if final.exists():
            return final
        cfg=self.spec["models"][model]
        if model=="clip":
            # YFCC test rows have media IDs and URLs. The metadata used for
            # local questions must carry each photo's own title or caption.
            captions=c/"collection-captions.jsonl"
            if not captions.exists():
                write_jsonl(captions,(row for row in lines(self.dataset(name,"corpus")) if row["text"].strip()))
            text_source=captions
        else:
            text_source=self.dataset(name,"corpus")
        return train_local_probe(self.native(c),path/"atlas.bin",c/"documents.f32",text_source,c,
            cfg,self.spec["questions"],self.spec["probe"],calibration["candidates"],self.read_size()//136)

    def experiment(self, model, stage):
        path=self.root/"atlases"/model
        calibration=read(path/"calibration.json")
        rows=[]
        controls={}
        overrides=path/"baseline-validation.json"
        if overrides.exists():
            controls=read(overrides)
        for n in self.exp["transfer"][model]:
            c=path/n
            row=dict(name=n, documents=str(c/"documents.f32"),queries=str(c/"queries.f32"),
                     reference=str(path/"reference.f32"),canonical_only=model=="e5")
            if model=="bge" and n in self.exp["transfer"]["random_axes"]:
                row["random_axes"]=str(path/"random.bin")
            if n in controls:
                row.update(controls[n])
            if model!="e5" and stage=="transfer":
                row["local_probe_atlas"]=str((c/"local-probe-atlas.bin").resolve(strict=True))
            rows.append(row)
        per_site=path/"writer-runs.json"
        if stage=="interchange":
            sites=read(per_site)
            for row in rows:
                if row["name"] in sites:
                    row.update(sites[row["name"]])
        cfg=dict(**self.exp,mode="production",prepared=1,cli=str(self.cli),output=str(path/"experiments"),
                 truth_dir=str(path/"labels"),
                 quake_bridge=os.environ.get("GRATICULE_QUAKE_BRIDGE"),
                 flat_probe_atlas=str(path/"flat-probe/atlas.bin"), scratch=str(self.scratch),
                 read_size=self.read_size(),atlas=str(path/"atlas.bin"),flat_atlas=str(path/"flat.bin"),
                 tau=calibration["tau"]["0.95"],theta=calibration["theta"],collections=rows)
        if stage=="runs":
            with tempfile.TemporaryDirectory(dir=self.scratch,prefix="graticule-msmarco-") as work:
                msmarco=next(row for row in rows if row["name"]=="msmarco")
                for key in ("documents","queries"):
                    source=Path(msmarco[key])
                    dest=Path(work)/source.name
                    shutil.copyfile(source,dest)
                    msmarco[key]=str(dest)
                execute(cfg,[stage])
        else:
            execute(cfg,[stage])

    def stage7(self):
        combined={}
        for m,_,_ in self.roots():
            self.experiment(m,"transfer")
            if m=="e5":continue
            combined.update(read(self.root/"atlases"/m/"experiments"/"transfer.json"))
        digest_reports(self.root/"M10.json",combined)

    def stage8(self):
        instance_store(self.scratch)
        bridge=os.environ.get("GRATICULE_QUAKE_BRIDGE")
        if not bridge or not Path(bridge).is_file():
            raise RuntimeError("stage 8 requires the official Quake bridge executable")
        path=self.root/"atlases/bge"
        key=path/"baseline-validation.json"
        if not key.exists():
            docs=path/"msmarco/documents.f32"
            validation=path/"labels/validation.f32"
            controls=validate(self.cli,path/"validation",docs,validation,path/"atlas.bin",self.read_size()//136,
                              self.exp,path/"labels/truth-validation.txt")
            put_json(key,{"msmarco":controls})
        self.experiment("bge","runs")

    def stage9(self):
        self.experiment("bge","interchange")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",type=int,choices=range(1,10))
    parser.add_argument("--root",required=True)
    parser.add_argument("--scratch",required=True)
    parser.add_argument("--datasets",default="configs/datasets.json")
    parser.add_argument("--cli",default="build/graticule_cli")
    parser.add_argument("--aws-config",default="configs/aws.json")
    args=parser.parse_args()
    runner=Stages(args.cli,args.root,args.datasets,args.scratch,args.aws_config)
    checkpoints=runner.root/"checkpoints"
    checkpoints.mkdir(exist_ok=True)
    stage=args.stage
    out=checkpoints/f"{stage}.json"
    if stage>1 and (not (p:=checkpoints/f"{stage-1}.json").exists() or read(p)["status"]!="complete"):
        raise RuntimeError(f"complete and report stage {stage-1} before starting stage {stage}")
    if out.exists() and read(out)["status"]=="complete":
        print(f"Stage {stage} already complete: {out}")
        return
    start=time.time()
    config_hashes={p:digest(p) for p in ("configs/atlases.json","configs/experiments.json",
                 "configs/measurements.json",args.datasets,args.aws_config)}
    try:
        if stage>1:
            runner.read_size()
        getattr(runner,f"stage{stage}")()
    except Exception as e:
        put_json(out,{"status":"failed","stage":stage,"error":str(e),"config_hashes":config_hashes,
                      "elapsed_seconds":time.time()-start})
        raise
    put_json(out,{"status":"complete","stage":stage,"config_hashes":config_hashes,"elapsed_seconds":time.time()-start})
    print(f"Stage {stage} complete: {out}")


if __name__=="__main__":
    main()
