from pathlib import Path
import tempfile

from . import probe
from .common import put_json
from .ground_truth import ground_truth
from .prepare import encode_model, generate_questions


def train_local_probe(native, atlas, documents, source, root, model, questions, options, candidates, capacity):
    root=Path(root)
    qs=root/"local-questions.jsonl"
    cfg=dict(questions, count=options["local_questions"],seed=options["seed"]+11)
    if not qs.exists():
        generate_questions(cfg,source,qs)
    projected=root/"local-queries.f32"
    if not projected.exists():
        with tempfile.TemporaryDirectory(dir=root) as t:
            tmp=Path(t)/"encoder.f32"
            encode_model(model,qs,tmp,"query")
            native.call("local-queries-normalize","normalize",data=tmp,out=projected)
    truth=root/"local-queries-truth.txt"
    if not truth.exists():
        ground_truth([documents],projected,truth,seed=options["seed"])
    raw=native.call("local-probe-training","probe-examples",atlas=atlas,data=documents,query=projected,
                    truth=truth,capacity=capacity,k=10,candidates=candidates,prepared=1)
    data=list(probe.groups(raw))
    model_params=probe.fit(data,cfg["seed"],options["width"])
    weights=root/"local-weights.txt"
    probe.export(model_params,weights,candidates,options["expansion_cap"],{})
    finished=root/"local-probe-atlas.bin"
    native.call("local-probe-attach","attach",atlas=atlas,weights=weights,out=finished)
    put_json(root/"local-probe.json",{"training_query_count":len(data),"candidate_count":candidates,
             "seed":cfg["seed"],"native_training_inputs":str(raw)})
    return finished
