"""Corpus and query acquisition adapters for the production datasets."""
import argparse
import bz2
import gzip
import csv
import hashlib
import heapq
import json
import random
import re
import shutil
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .common import digest, put_json

CAMERA = re.compile(r"^(IMG|DSC|DSCN|P)[_ -]?\d+$", re.I)


def download(url, target, md5=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    if not target.exists():
        start = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
        with urllib.request.urlopen(request, timeout=120) as response:
            resume = start and response.status == 206
            with partial.open("ab" if resume else "wb") as out:
                shutil.copyfileobj(response, out, length=1024**2)
        partial.replace(target)
    if md5:
        with target.open("rb") as file:
            actual = hashlib.file_digest(file, "md5").hexdigest()
        if actual != md5:
            raise ValueError(f"BEIR archive checksum differs for {target}")
    return target


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    tmp.replace(path)
    return count


def lines(path):
    with open(path, encoding="utf-8") as file:
        yield from map(json.loads, file)


def summary(root, spec):
    corpus = root/"corpus.jsonl"
    queries = root/"queries.jsonl"
    docs = sum(1 for _ in lines(corpus))
    query_count = sum(1 for _ in lines(queries))
    info = dict(source=spec.get("source"), snapshot=spec.get("snapshot"), documents=docs,
                expected_documents=spec["documents"], queries=query_count, expected_queries=spec["queries"],
                corpus_sha256=digest(corpus), queries_sha256=digest(queries),
                document_count_matches=docs==spec["documents"])
    put_json(root/"dataset.json", info)
    if (docs != spec["documents"] and spec["kind"] != "bioasq") or query_count != spec["queries"]:
        raise ValueError(f"dataset counts differ: {root/'dataset.json'}")
    return info


def beir(root, spec):
    source = download(spec["source"],root/"source.zip",spec["md5"])
    prefix = spec["name"] + "/"
    with zipfile.ZipFile(source) as z:
        with z.open(prefix+"qrels/"+spec["split"]+".tsv") as raw:
            ids = {line.decode().split("\t", 1)[0] for line in raw if not line.startswith(b"query-id")}
        with z.open(prefix+"corpus.jsonl") as raw:
            write_jsonl(root/"corpus.jsonl", (json.loads(row) for row in raw))
        with z.open(prefix+"queries.jsonl") as raw:
            queries = (json.loads(row) for row in raw)
            write_jsonl(root/"queries.jsonl", (row for row in queries if str(row["_id"]) in ids))
        if spec["name"] == "msmarco":
            with z.open(prefix+"qrels/train.tsv") as raw:
                train_ids={line.decode().split("\t",1)[0] for line in raw if not line.startswith(b"query-id")}-ids
            with z.open(prefix+"queries.jsonl") as raw:
                q=(json.loads(row) for row in raw)
                write_jsonl(root/"validation_pool.jsonl",(row for row in q if str(row["_id"]) in train_ids))


def bioasq(root, spec):
    # The upstream reconstruction uses Task 9a v.2020 for documents and
    # the five 2020 Task 8b batches for queries. Preserve source order.
    snapshot_path=spec.get("documents_path")
    batches=spec.get("task8b_test_files")
    addendum=spec.get("beir_addendum_csv")
    if not snapshot_path or not batches or not addendum or len(batches)!=5:
        raise ValueError("supply the Task 9a Training v.2020 archive, official BEIR addendum CSV, and five Task 8b batch files")
    path=Path(snapshot_path)
    opener = gzip.open if path.suffix==".gz" else bz2.open if path.suffix==".bz2" else open
    def docs():
        with opener(path,"rt",encoding="utf-8") as file:
            if spec.get("array_prefix"):
                import ijson
                records=ijson.items(file,spec["array_prefix"])
            else:
                records=map(json.loads,file)
            for row in records:
                yield {"_id":str(row["pmid"]), "title":row.get("title") or "",
                       "text":row.get("abstractText") or ""}
        # Fixed upstream additions are part of BEIR's reconstruction protocol.
        # The actual row count never influences what is appended.
        with open(addendum,encoding="utf-8-sig",newline="") as file:
            columns=spec["addendum_columns"]
            for row in csv.DictReader(file):
                yield {"_id":str(row[columns["id"]]),"title":row[columns["title"]],"text":row[columns["text"]]}
    write_jsonl(root/"corpus.jsonl",docs())
    put_json(root/"bioasq-sources.json",{"snapshot":spec["snapshot"],"snapshot_sha256":digest(path),
             "beir_addendum_sha256":digest(addendum),"test_batch_sha256":[digest(p) for p in batches]})
    def queries():
        for path in batches:
            for row in json.loads(Path(path).read_text())["questions"]:
                yield {"_id":row["id"],"text":row["body"]}
    write_jsonl(root/"queries.jsonl",queries())


def miracl(root, spec):
    from datasets import load_dataset
    corpus=load_dataset("miracl/miracl-corpus","ja",split="train",streaming=True,revision=spec["corpus_revision"])
    write_jsonl(root/"corpus.jsonl",({"_id":row["docid"],"title":row["title"],"text":row["text"]} for row in corpus))
    query=load_dataset("miracl/miracl","ja",split="dev",streaming=True,revision=spec["query_revision"])
    write_jsonl(root/"queries.jsonl",({"_id":row["query_id"],"text":row["query"]} for row in query))


def yfcc(root, spec):
    # Sample by deterministic random priority using the original metadata order.
    # Decode titles after reading the unescaped tab-separated columns.
    catalog=spec.get("metadata_file")
    if not catalog:
        raise ValueError("YFCC requires the official metadata file (metadata_file)")
    photo_count, query_count=spec["documents"],spec["queries"]
    rng=random.Random(spec["seed"])
    photos=[]
    opener=bz2.open if str(catalog).endswith(".bz2") else open
    def rows():
        with opener(catalog,"rt",encoding="utf-8") as f:
            for line in f:
                v=line.rstrip("\n").split("\t")
                c=spec["columns"]
                if len(v)!=c["width"] or v[c["media_type"]] not in {"0","1"}:
                    raise ValueError(f"unexpected YFCC schema or media type in row width {len(v)}")
                if v[c["media_type"]]=="0":
                    yield v[c["id"]],v[c["title"]],v[c["url"]]
    def update(heap, rank, item, capacity):
        record=(-rank,item)
        if len(heap)<capacity:
            heapq.heappush(heap,record)
        elif record>heap[0]:
            heapq.heapreplace(heap,record)
    for ident,title,url in rows():
        update(photos,rng.getrandbits(128),(ident,url,urllib.parse.unquote_plus(title).strip()),photo_count)
    seen={row[0] for _,row in photos}
    write_jsonl(root/"corpus.jsonl",({"_id":id,"url":url,"text":title} for _,(id,url,title) in sorted(photos,reverse=True)))
    queries=[]
    for ident,raw_title,url in rows():
        if ident in seen:
            continue
        title=urllib.parse.unquote_plus(raw_title).strip()
        if title and not CAMERA.fullmatch(title):
            update(queries,rng.getrandbits(128),(ident,title),query_count)
    write_jsonl(root/"queries.jsonl",({"_id":id,"text":title} for _,(id,title) in sorted(queries,reverse=True)))


def prepare(config, root):
    outputs={}
    for item in config:
        dest=Path(root)/item["name"]
        dest.mkdir(parents=True, exist_ok=True)
        adapters={"beir": beir,"bioasq":bioasq,"miracl":miracl,"yfcc":yfcc}
        if not (dest/"dataset.json").exists():
            adapters[item["kind"]](dest,item)
        outputs[item["name"]]=summary(dest,item)
    return outputs


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("root")
    args=parser.parse_args()
    outputs=prepare(json.loads(Path(args.config).read_text()), args.root)
    print(json.dumps(outputs,indent=2))
