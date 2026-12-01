"""Write runs with each of two CLI builds (AArch64 and x86-64) and verify them with the other."""
import argparse
from pathlib import Path

from graticule.common import Native,digest,put_json,read_run,summarize
from graticule.ground_truth import ground_truth


def verify(arm_cli,x86_cli,fixture,dest):
    fixture,dest=Path(fixture).resolve(),Path(dest).resolve()
    atlas=fixture/"atlas.bin"
    args={"atlas":atlas,"atlas_hash":digest(atlas),"prepared":1,"seed":46017}
    arm=Native(arm_cli,dest/"raw-arm")
    x86=Native(x86_cli,dest/"raw-x86")
    checks={}
    for source,target,label,data,offset in (
        (arm,x86,"arm-to-x86","a.f32",0),
        (x86,arm,"x86-to-arm","b.f32",288),
    ):
        p=dest/label
        source.call(label,"write",**args,data=fixture/data,offset=offset,runs=3,out=p)
        raw=target.call(label,"check",**args,data=fixture/data,offset=offset,runs=p)
        checks[label]=summarize(raw)
        if checks[label]["address_mismatches"] or checks[label]["code_mismatches"]:
            raise RuntimeError("cross-architecture mismatch")
    a,b=fixture/"a.f32",fixture/"b.f32"
    query=fixture/"union.queries.f32"
    truth=dest/"union-truth.txt"
    ground_truth([a,b],query,truth,device="synthetic-cpu")
    shared={"atlas":atlas,"atlas_hash":args["atlas_hash"],"capacity":10,"prepared":1}
    rows={"data":a,"other":b,"other_offset":288,"query":query,"k":10,"truth":truth,"epsilon":-1}
    original={"runs":dest/"arm-to-x86","other_runs":dest/"x86-to-arm"}
    raw=x86.call("reader-union","open",**shared,**rows,**original,disjoint=1)
    x86.call("reader-merge","merge",**shared,**original,out=dest/"merged")
    merged=x86.call("reader-merged-query","open",**shared,**rows,runs=dest/"merged",disjoint=1)
    q1=read_run(raw)[1]
    q2=read_run(merged)[1]
    if not q1 or [q["ids"] for q in q1]!=[q["ids"] for q in q2]:
        raise RuntimeError("interchange search differs from merge")
    if any(q["recall"]!=1 for q in q1):
        raise RuntimeError("full synthetic union failed exact reference")
    checks["reader"]={"queries_checked":len(q1),"distinct_return_ids_equal_after_merge":True}
    put_json(dest/"interchange.json",checks)
    print(checks)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("x86")
    p.add_argument("fixture")
    p.add_argument("dest")
    a=p.parse_args()
    verify(a.arm,a.x86,a.fixture,a.dest)
