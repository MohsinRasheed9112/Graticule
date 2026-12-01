"""Render measured Table 2 and Table 3 cells from completed production outputs."""
import argparse
import json
from pathlib import Path


def read(run, model, name):
    f = run/"atlases"/model/"experiments"/f"{name}.json"
    state = json.loads(f.read_text())
    config = json.loads((f.parent/"config.json").read_text())
    if config["mode"] != "production":
        raise ValueError("paper export requires a production result")
    return state


def cell(x, digits=2):
    return "not run" if x is None else f"{x:.{digits}f}"


def main(run, output):
    t2 = read(run, "bge", "transfer")
    t2.update(read(run, "clip", "transfer"))
    t3 = read(run, "bge", "runs")
    output.mkdir(parents=True, exist_ok=True)
    with (output/"table2.tex").open("w") as file:
        for name, title in (("msmarco","MS MARCO"),("nq","NQ"),("yfcc","YFCC-10M"),
                            ("bioasq","BioASQ"),("miracl-ja","MIRACL-ja")):
            row=t2[name]
            controls = row["methods"]
            ratios = [cell(controls[k].get("ratio_vs_k")) for k in ("own","sign","flat","atlas","private")]
            share = cell(100 * controls["private"]["private_share"], 1) + r"\%"
            file.write(" & ".join([title,cell(row["jsd"]),*ratios,share])+" "+chr(92)*2+"\n")
    with (output/"table3.tex").open("w") as file:
        for name, title in (("ivf_per_run","IVF per run"),("hnsw","HNSW per run"),
                            ("global","Global IVF, deployment"),("flat","Flat k-means, reference"),
                            ("graticule","Graticule")):
            latency=[cell(t3[s][name].get("median_mean_ms"), 1) for s in ("1","32","128")]
            compact = cell(t3["32"][name].get("compact_seconds"), 1)
            first = cell(t3["1"][name].get("first_query_seconds"), 1)
            drift = ("n/a" if name in {"ivf_per_run","hnsw"} else
                     cell(t3["drift"][name].get("ratio_vs_union")))
            file.write(" & ".join([title,*latency,compact,first,drift])+" "+chr(92)*2+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    main(a.run,a.output)
