import unittest, tempfile, json
from pathlib import Path
import pandas as pd
from src.splitting.build_splits import build, SCENARIOS, MODES

class TestSplit(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"data/annotated").mkdir(parents=True)
            (root/"data/preprocessed").mkdir()
            rows=[]
            for g in range(12):
                for i,l in enumerate(["negative","neutral","positive"]*4):
                    rows.append(dict(sample_uid=f"CMT_{g}_{i}",event_id=f"E{g}",event_type="drama" if g%2 else "positive",
                        KOL_name=f"KOL {g}",post_id=str(1000+g),post_url=f"https://facebook.com/{1000+g}",
                        comment_text_clean=f"unique message {g} {i}",label=l,label_source="human" if i<9 else "gemini-3.8-flash",
                        gold_round="1" if i==0 else ""))
            raw=pd.DataFrame(rows)
            raw.loc[[0,12],"comment_text_clean"]="same repeated text"
            raw.to_csv(root/"data/annotated/annotation.csv",index=False)
            raw.to_csv(root/"data/annotated/labels.csv",index=False)
            for sc in SCENARIOS:
                for mode in MODES:
                    x=raw.copy();x[f"text_{mode}"]=x.comment_text_clean
                    if sc==SCENARIOS[0] and mode=="svm": x.loc[2,"text_svm"]=""
                    x.to_csv(root/f"data/preprocessed/{sc}_{mode}_9442.csv",index=False)
            cfg=dict(seed=42,trials=1000,ratios=[.7,.15,.15],expected_rows=len(raw),
                expected_labels=raw.label.value_counts().to_dict(),expected_groups=12,
                expected_source_counts=raw.label_source.value_counts().to_dict(),quarantine_ids=["CMT_0_1"],
                annotation="data/annotated/annotation.csv",labels="data/annotated/labels.csv",preprocessed="data/preprocessed",
                revision="9442",output="data/splits/v1",human_only_evaluation=True)
            report=build(root,cfg)
            self.assertEqual(report["checks"],"PASS")
            base=root/cfg["output"]
            m=pd.read_csv(base/"split_manifest.csv")
            self.assertEqual(len(m),len(raw))
            self.assertEqual(m.groupby("event_id").split.nunique().max(),1)
            self.assertTrue((m[m.eligible & m.split.ne("train")].label_source=="human").all())
            self.assertFalse(m.set_index("sample_uid").loc["CMT_0_1","eligible"])
            self.assertFalse(m.set_index("sample_uid").loc["CMT_0_2","eligible"])
            for s in ["train","validation","test"]:
                ids=set(m[m.eligible & m.split.eq(s)].sample_uid)
                for sc in SCENARIOS:
                    for mode in MODES:
                        self.assertEqual(ids,set(pd.read_csv(base/f"{sc}_{mode}/{s}.csv").sample_uid))
            cfg["output"]="data/splits/v2"
            second=build(root,cfg)
            self.assertEqual(report["manifest_sha256"],second["manifest_sha256"])
            # Corruption must prevent a new output.
            p=root/f"data/preprocessed/{SCENARIOS[0]}_svm_9442.csv"
            x=pd.read_csv(p);x.loc[0,"label"]="positive";x.to_csv(p,index=False)
            cfg["output"]="data/splits/bad"
            with self.assertRaises(ValueError): build(root,cfg)
            self.assertFalse((root/cfg["output"]).exists())
if __name__=="__main__": unittest.main()
