import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from graticule.common import digest, mapped, matrix, meets_recall, summarize
from graticule.datasets import bioasq, summary, write_jsonl, yfcc
from graticule.common import put_json
from graticule.experiments import Experiments
from graticule.ground_truth import ground_truth, pool_ground_truth
from graticule.measurements import code_capacity, instance_store, quartiles
from graticule.pipeline import Stages
from graticule.probe import fit, validation_loss


class FixtureChecks(unittest.TestCase):
    def test_ground_truth_ties_and_matrix(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            x=np.array([[1,0],[0,1],[1,0],[-1,0]],dtype=np.float32)
            matrix(p/"x",x)
            matrix(p/"q",x[:1])
            ground_truth([p/"x"],p/"q",p/"answer",device="synthetic-cpu")
            self.assertEqual((p/"answer").read_text().strip(),"0 2 1 3")
            np.testing.assert_equal(mapped(p/"x"),x)

    def test_bioasq_reconstruction_preserves_count_difference(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            write_jsonl(p/"records",[{"pmid":"x","title":"T","abstractText":"A"}])
            (p/"supplement.csv").write_text("pmid,title,abstractText\ny,second,body\n")
            files=[]
            for i in range(5):
                f=p/f"batch-{i}.json"
                f.write_text(json.dumps({"questions":[{"id":str(i),"body":"Fixture"}]}))
                files.append(f)
            spec={"kind":"bioasq","documents_path":p/"records","beir_addendum_csv":p/"supplement.csv",
                  "task8b_test_files":files,"source":"fixture", "snapshot":"fixture",
                  "documents":3,"queries":5,
                  "addendum_columns":{"id":"pmid","title":"title","text":"abstractText"}}
            bioasq(p,spec)
            result=summary(p,spec)
            self.assertEqual(result["documents"],2)
            self.assertFalse(result["document_count_matches"])
            self.assertEqual(result["corpus_sha256"],digest(p/"corpus.jsonl"))
            with self.assertRaises(ValueError):
                summary(p,{**spec,"kind":"beir"})

    def test_yfcc_titles_are_from_heldout_photos(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            s=p/"source.tsv"
            s.write_text("\n".join(f"{i}\tPhoto+{i}\tu\t{int(i==21)}" for i in range(22))+"\n")
            yfcc(p,{"metadata_file":s,"seed":4,"documents":6,"queries":8,
                    "columns":{"width":4,"id":0,"title":1,"url":2,"media_type":3}})
            docs={json.loads(line)["_id"] for line in (p/"corpus.jsonl").read_text().splitlines()}
            queries=[json.loads(line) for line in (p/"queries.jsonl").read_text().splitlines()]
            self.assertTrue(docs.isdisjoint({q["_id"] for q in queries}))
            self.assertNotIn("21",docs|{q["_id"] for q in queries})
            self.assertTrue(all(q["text"].startswith("Photo ") for q in queries))

    def test_code_capacity_and_bootstrap(self):
        settings={"bge_dimension":1024,"bits":1,"correction_factors":2,"bytes_per_factor":4}
        self.assertEqual(code_capacity(settings,256*1024)["capacity"],1927)
        rows=list(quartiles([(7,np.arange(16,dtype=float).reshape(8,2))],16,42))
        self.assertEqual(len(rows),6)
        self.assertTrue(all(e["relative_se"]>=0 for e in rows))

    def test_m5_uses_instance_store_and_preserves_the_report_gate(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            mount = root/"scratch"
            mount.mkdir()
            disk = root/"nvme1n1"
            (disk/"device").mkdir(parents=True)
            model = disk/"device"/"model"
            model.write_text("Amazon EC2 NVMe Instance Storage\n")
            part = disk/"nvme1n1p1"
            part.mkdir()
            (part/"partition").write_text("1\n")
            sysfs = root/"sysfs"
            sysfs.mkdir()
            (sysfs/"259:4").symlink_to(part)
            result = {"filesystems": [{"target": str(mount), "maj:min": "259:4", "fstype": "xfs"}]}
            with patch("graticule.measurements.subprocess.run",return_value=SimpleNamespace(stdout=json.dumps(result))):
                self.assertEqual(instance_store(mount,sysfs)["devices"][0]["name"], "nvme1n1")
                model.write_text("Amazon Elastic Block Store\n")
                with self.assertRaisesRegex(ValueError, "Elastic Block Store"):
                    instance_store(mount,sysfs)
            runner = object.__new__(Stages)
            runner.root, runner.measure = root, {"M5": {"paper_default_bytes": 262144}}
            put_json(root/"fio/M5.json", {"smallest_read_bytes": 131072})
            with self.assertRaisesRegex(RuntimeError, "M5 yielded 131072"):
                runner.read_size()
            put_json(root/"accept-M5.json", {"value": 131072})
            self.assertEqual(runner.read_size(), 131072)

    def test_cpu_stage_reads_prepared_labels_and_preserves_pooled_order(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            a, b = root/"aq", root/"bq"
            matrix(a, [[1, 0], [0, 1]])
            matrix(b, [[-1, 0]])
            truth_a, truth_b = root/"truth-union-a.txt", root/"truth-union-b.txt"
            truth_a.write_text("2 0 1\n1 2 0\n")
            truth_b.write_text("0 1 2\n")
            put_json(str(truth_a)+".fp64-check.json", {"checked": [0], "disagreements": []})
            put_json(str(truth_b)+".fp64-check.json",
                     {"checked": [0], "disagreements": [{"query": 0, "fp32":[0], "fp64":[1]}]})
            queries, truth = root/"union-pooled.f32", root/"truth-union-pooled.txt"
            pool_ground_truth(a,b,truth_a,truth_b,queries,truth)
            np.testing.assert_equal(mapped(queries), [[1,0],[0,1],[-1,0]])
            self.assertEqual(truth.read_text(), truth_a.read_text()+truth_b.read_text())
            checks = json.loads(Path(str(truth)+".fp64-check.json").read_text())
            self.assertEqual(checks["checked"], [0,2])
            self.assertEqual(checks["disagreements"][0]["query"], 2)
            benchmark = object.__new__(Experiments)
            benchmark.cfg, benchmark.production = {"truth_dir": root}, True
            with patch("graticule.experiments.ground_truth") as generate:
                self.assertEqual(benchmark.labels("union-pooled", [], queries), truth)
                with self.assertRaisesRegex(FileNotFoundError, "Stage 6 GPU ground truth"):
                    benchmark.labels("unprepared", [], queries)
                generate.assert_not_called()

    def test_mean_recall_at_threshold(self):
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td)/"queries.tsv"
            recalls=[.9,1,.7,1,1,.9,.9,.9,1,1,1,1,1,1,.9,1,.9,1]
            raw.write_text("".join(f"Q\t{i}\t0\t1\t10\t10\t{r}\t{r}\t1\n"
                                   for i,r in enumerate(recalls)))
            self.assertAlmostEqual(summarize(raw)["recall"], .95)
            self.assertTrue(meets_recall(np.nextafter(.95, 0), .95))
            self.assertFalse(meets_recall(.949999, .95))

    def test_probe_training(self):
        x=np.asarray([[0]*7,[1]*7],dtype=float)
        groups=[(x,np.asarray([0.,1.,0.]))]*25
        initial=fit(groups,17,width=4,epochs=0)
        learned=fit(groups,17,width=4,epochs=8)
        self.assertLess(validation_loss(learned,groups),validation_loss(initial,groups))
