"""Reference corpus construction and model encoding for the production stages."""
from itertools import islice
from pathlib import Path
import random
import re
import time
import urllib.request

import numpy as np

from .common import HEADER, MAGIC, digest, put_json
from .datasets import download, lines, write_jsonl

SENTENCE = re.compile(r"(?<=[.!?])\s+")
WORDS = re.compile(r"\w+", re.UNICODE)


def passage_rows(documents, max_words):
    for i, doc in enumerate(documents):
        buffer=[]
        chunk=0
        for sentence in SENTENCE.split(doc["text"]):
            words=sentence.split()
            if len(words)>max_words:
                # The bound and a sentence boundary cannot both hold here.
                if buffer:
                    yield dict(_id=f"c4:{i}:{chunk}",text=" ".join(buffer))
                    chunk+=1
                    buffer=[]
                continue
            if len(buffer)+len(words)>max_words:
                yield dict(_id=f"c4:{i}:{chunk}",text=" ".join(buffer))
                chunk+=1
                buffer=[]
            buffer.extend(words)
        if buffer:
            yield dict(_id=f"c4:{i}:{chunk}",text=" ".join(buffer))


def shingles(text):
    tokens=WORDS.findall(text.casefold())
    return {" ".join(tokens[j:j+5]).encode() for j in range(len(tokens)-4)}


def text_reference(cfg, test_paths, out):
    from datasets import load_dataset
    from datasketch import MinHash, MinHashLSH

    signature_width=cfg["minhash_permutations"]
    index=MinHashLSH(threshold=0.8,num_perm=signature_width)
    tests, exact = [], set()
    def signature(items):
        obj=MinHash(num_perm=signature_width,seed=cfg["seed"])
        obj.update_batch(sorted(items))
        return obj
    def normalized(text):return " ".join(WORDS.findall(text.casefold()))
    for path in test_paths:
        for row in lines(path):
            text=normalized(row["text"])
            exact.add(text)
            words=shingles(text)
            if words:
                index.insert(len(tests),signature(words))
                tests.append(words)
    stream=load_dataset("allenai/c4","en",streaming=True,split="train",revision=cfg["revision"])
    rng=random.Random(cfg["seed"])
    selected=[]
    overlap={"exact_test":0,"near_test":0,"duplicate_reference":0}
    seen=set()
    eligible=0
    for row in passage_rows(stream,cfg["max_words"]):
        txt=normalized(row["text"])
        if txt in exact:
            overlap["exact_test"]+=1
            continue
        if txt in seen:
            overlap["duplicate_reference"]+=1
            continue
        w=shingles(txt)
        if w and any(len(w & tests[i])/len(w | tests[i])>=.8 for i in index.query(signature(w))):
            overlap["near_test"]+=1
            continue
        seen.add(txt)
        if eligible<cfg["reference_count"]:
            selected.append(row)
        else:
            j=rng.randrange(eligible+1)
            if j < len(selected):
                selected[j]=row
        eligible+=1
    if len(selected)!=cfg["reference_count"]:
        raise ValueError("incorrect C4 reference length")
    write_jsonl(out,selected)
    lengths=np.asarray([len(row["text"].split()) for row in selected])
    put_json(str(out)+".dedup.json",dict(source="allenai/c4/en/train", eligible=eligible, **overlap,
            sha256=digest(out), length_percentiles=np.percentile(lengths,[0,25,50,75,95,100]).tolist(),
            minhash_permutations=signature_width, jaccard_threshold=0.8))


def generate_questions(cfg, documents, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("question generation requires a GPU")
    token=AutoTokenizer.from_pretrained(cfg["model"],revision=cfg["revision"],padding_side="left")
    network=AutoModelForCausalLM.from_pretrained(cfg["model"],revision=cfg["revision"],
                                                torch_dtype=torch.bfloat16,device_map="auto").eval()
    n=sum(1 for _ in lines(documents))
    indices=set(random.Random(cfg["seed"]).sample(range(n),cfg["count"]))
    rows=(row for i,row in enumerate(lines(documents)) if i in indices)
    start=time.perf_counter()
    def generated():
        while batch:=list(islice(rows,cfg["batch"])):
            text=[token.apply_chat_template([{"role":"user","content":cfg["prompt"].format(text=row["text"])}],
                                              tokenize=False,add_generation_prompt=True) for row in batch]
            encoded=token(text,return_tensors="pt",padding=True).to(network.device)
            with torch.inference_mode():
                result=network.generate(**encoded,do_sample=False,max_new_tokens=cfg["max_new_tokens"],
                                        pad_token_id=token.eos_token_id)
            for row,value in zip(batch,token.batch_decode(result[:,encoded["input_ids"].shape[1]:],skip_special_tokens=True)):
                value=value.strip()
                if not value:
                    raise ValueError(f"empty generated question: {row['_id']}")
                yield dict(_id=row["_id"],text=value)
    n=write_jsonl(out,generated())
    put_json(str(out)+".metadata.json",dict(config=cfg,count=n,seconds=time.perf_counter()-start,sha256=digest(out)))


def encode_model(cfg, source, out, role):
    import torch
    from PIL import Image
    if not torch.cuda.is_available():
        raise RuntimeError("production embedding requires a GPU")
    torch.backends.cuda.matmul.allow_tf32=False
    name=cfg["id"]
    is_clip=cfg["kind"]=="clip"
    if is_clip:
        import open_clip
        p=download(cfg["weights_url"],cfg["weights_path"])
        if digest(p)!=cfg["weights_sha256"]:
            raise ValueError("OpenAI CLIP weights checksum differs")
        net,_,preprocess=open_clip.create_model_and_transforms("ViT-B-32",pretrained=str(p),device="cuda")
        token=open_clip.get_tokenizer("ViT-B-32")
        net.eval()
    else:
        from transformers import AutoModel, AutoTokenizer
        token=AutoTokenizer.from_pretrained(name,revision=cfg["revision"])
        net=AutoModel.from_pretrained(name,revision=cfg["revision"]).eval().cuda()
    n=0
    d=cfg["dimension"]
    start=time.perf_counter()
    raw=Path(str(out)+".tmp")
    with raw.open("wb+") as file, torch.inference_mode():
        file.write(len(MAGIC).to_bytes(8,"little")+MAGIC+d.to_bytes(4,"little")+bytes(8))
        rows=lines(source)
        while batch:=list(islice(rows,cfg["batch"])):
            if is_clip:
                if role=="query":
                    v=net.encode_text(token([r["text"] for r in batch]).cuda())
                else:
                    items=[]
                    for r in batch:
                        if "path" in r:
                            img=Image.open(r["path"])
                        else:
                            img=Image.open(urllib.request.urlopen(r["url"],timeout=30))
                        with img:
                            items.append(preprocess(img.convert("RGB")))
                    v=net.encode_image(torch.stack(items).cuda())
            else:
                prefix = (("query: " if role=="query" else "passage: ") if cfg["kind"]=="e5" else "")
                messages=[prefix+((r.get("title","")+" ").lstrip() if role=="document" and r.get("title") else "") + r["text"] for r in batch]
                features=token(messages,padding=True,truncation=True,max_length=cfg["max_length"],return_tensors="pt").to("cuda")
                hid=net(**features).last_hidden_state
                if cfg["kind"]=="e5":
                    mask=features["attention_mask"].unsqueeze(-1)
                    v=(hid*mask).sum(1)/mask.sum(1)
                else:
                    v=hid[:,0]
            v=torch.nn.functional.normalize(v.float(),dim=1)
            if v.shape[1]!=d or not torch.isfinite(v).all():
                raise ValueError("invalid model output")
            file.write(v.cpu().numpy().astype("<f4",copy=False).tobytes())
            n+=len(batch)
        file.seek(HEADER-8);file.write(n.to_bytes(8,"little"))
    raw.replace(out)
    put_json(str(out)+".metadata.json",dict(model=cfg,role=role,count=n,seconds=time.perf_counter()-start,sha256=digest(out)))
