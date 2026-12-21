"""Synthetic fixtures only. No real Test access, no GPU or model downloads."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluation import final_evaluation as f


class FinalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        changes = dict(ROOT=root,OUT=root,BASE=root,LOCK=root/"lock.json",RUN=root/"run.json",CACHE=root/"cache",
                       VIEWS={k:root/k for k in f.VIEWS})
        mock = patch.multiple(f,**changes)
        mock.start()
        self.addCleanup(mock.stop)
        parts = []
        for k,counts in f.COUNTS.items():
            sources = [s for s,n in counts.items() for _ in range(n)]
            tmpdf = pd.DataFrame(dict(label_source=sources,split=k,eligible=True))
            for c in ["group_id","post_id","kol_key","event_id"]:
                tmpdf[c] = [k+str(i%5) for i in range(len(sources))]
            parts.append(tmpdf)
        full = pd.concat(parts+[pd.DataFrame({"eligible":[False]*483})],ignore_index=True)
        full.index = pd.Index(["u"+str(i) for i in full.index],name="sample_uid")
        full["label"] = np.resize(f.LABELS,len(full))
        self.full = full
        self.commit()

    def commit(self):
        path = self.root/"split_manifest.csv"
        self.full.to_csv(path)
        f.save(self.root/"audit.json",dict(seed=42,checks="PASS",manifest_sha256=f.digest(path)))

    def test_reject_nonhuman(self):
        self.full.loc["u8000","label_source"] = f.LLM
        self.commit()
        with self.assertRaisesRegex(ValueError,"sources"):
            f.manifest()

    def test_overlap(self):
        self.full.loc["u8000","kol_key"] = "train0"
        self.commit()
        with self.assertRaisesRegex(ValueError,"kol_key"):
            f.manifest()

    def test_bad_hash(self):
        (self.root/"split_manifest.csv").write_text("modified")
        with self.assertRaisesRegex(ValueError,"SHA256"):
            f.manifest()

    def test_prediction_cache(self):
        f.CACHE.mkdir()
        x = pd.Series(["a","b","c"],index=["u0","u1","u2"])
        views = {k:x.sample(frac=1,random_state=i) for i,k in enumerate(f.VIEWS)}
        class Fake:
            def predict(self,text):
                return [f.LABELS[ord(t)-97] for t in text]
        def probs(folder,series):
            return pd.get_dummies(series).astype(float)
        with patch.object(f,"cpu_model",return_value=Fake()),patch.object(f,"probabilities",probs):
            first = f.predict(views,True,"frozen")
        second = f.predict(views,True,"frozen")
        pd.testing.assert_frame_equal(first,second)
        for name in second:
            self.assertEqual(second.sort_index()[name].tolist(),f.LABELS)
        with self.assertRaises(ValueError):
            f.predict(views,True,"changed")

    def test_test_once_and_reports(self):
        _,parts = f.manifest()
        rows = parts["test"]
        for name,folder in f.VIEWS.items():
            folder.mkdir()
            col = "text_"+name.split("_")[0]
            raw = self.full.assign(**{col:self.full.index})
            raw.to_csv(folder/"raw.csv")
            raw.loc[rows.index,[col,"label"]].sample(frac=1,random_state=len(name)).to_csv(folder/"test.csv")
        f.save(f.LOCK,{"validation":f.EXPECTED})
        (self.root/"models/frozen_sc1").mkdir(parents=True)
        f.save(self.root/"models/frozen_sc1/package_checked.json",dict(freeze=f.digest(f.LOCK)))
        def fake(views,*args):
            return pd.DataFrame({k:rows.label for k in f.EXPECTED}).iloc[::-1]
        with patch.object(f,"source",lambda x:x/"raw.csv"),patch.object(f,"verify"),patch.object(f,"predict",fake):
            with patch.object(f,"predict",side_effect=RuntimeError("interruption")):
                with self.assertRaises(RuntimeError):
                    f.evaluate(False)
            f.evaluate(True)
            with self.assertRaises(ValueError):
                f.evaluate(False)
            with self.assertRaises(ValueError):
                f.evaluate(True)
        scores = pd.read_csv(self.root/"test_summary.csv")
        self.assertEqual(len(scores),10)
        self.assertTrue(scores.macro_f1.eq(1).all())
        self.assertEqual(len(pd.read_csv(self.root/"per_class.csv")),30)
        self.assertEqual(len(pd.read_csv(self.root/"ablation.csv")),4)
        with (self.root/"predictions.csv").open("a") as out:
            out.write("invalid")
        with self.assertRaises(ValueError):
            f.report()

    def test_events(self):
        self.full["label_source"] = ["human"]*7405+[f.LLM]*2037
        self.full["text_phobert"] = "test"
        self.full.to_csv(self.root/"ref.csv")
        window = pd.DataFrame(dict(sample_uid=["u"+str(i) for i in range(19990)],
                                   comment_text_clean="test",event_id="e",cmt_days_from_T=0))
        window.to_csv(self.root/"all.csv",index=False)
        f.save(f.LOCK,{})
        f.save(f.RUN,dict(status="complete",binding=dict(freeze=f.digest(f.LOCK))))
        def probs(folder,text):
            self.assertEqual(len(text),10548)
            return pd.DataFrame([[0.,0.,1.]]*len(text),columns=f.LABELS,index=text.index)
        with patch.multiple(f,verify=lambda:None,ROOT=self.root,manifest=lambda:(self.full,None),
                            source=lambda _:self.root/"ref.csv",probabilities=probs):
            f.events(self.root/"all.csv",None)
            data = f.indexed(self.root/"data/features/comments_t0_t14_sentiment.csv")
            self.assertTrue(data.loc[self.full.index,"label"].eq(self.full.label).all())
            self.assertEqual(data.label_source.eq("model_phobert_sc1").sum(),10548)
