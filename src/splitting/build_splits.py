"""T12: deterministic, shared, group-disjoint sentiment split."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import tempfile
import shutil
import numpy as np
import pandas as pd

SPLITS = ("train", "validation", "test")
LABELS = ("negative", "neutral", "positive")
SCENARIOS = ("sc1_simple_clean", "sc3_emoji_only", "sc4_emoji_visolex")
MODES = ("svm", "phobert")
UID = "sample_uid"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def norm(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())

def read(path, columns):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    require(set(columns)<=set(df), f"{path}: missing {set(columns)-set(df)}")
    df[UID] = df[UID].str.strip()
    require(df[UID].ne("").all() and df[UID].is_unique, f"{path}: blank/duplicate sample_uid")
    return df.set_index(UID).sort_index()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def group_components(df):
    # Union event, normalized KOL, and post identifiers; even multi-event KOLs stay together.
    parent = list(range(len(df)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for col in ("event_id", "kol_key", "post_id"):
        for i,v in enumerate(df[col]):
            key = (col, v)
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    members = {}
    for i,event in enumerate(df.event_id):
        members.setdefault(find(i),set()).add(event)
    return ["+".join(sorted(members[find(i)])) for i in range(len(df))]

def choose_groups(df, cfg):
    # Random search on whole groups, using stratification only (no model predictions).
    names = sorted(df.group_id.unique())
    require(len(names)>=6, "Too few independent groups")
    classes = list(LABELS)
    # eligible counts: total, each class, human total, human each class, event types
    types = sorted(df.event_type.unique())
    require(len(types)>=2, "Need both event types")
    vectors=[]
    for g in names:
        d=df[df.group_id.eq(g) & df.reason.eq("")]
        h=d[d.label_source.eq("human")]
        vectors.append([len(d),*[int(d.label.eq(c).sum()) for c in classes],
                        len(h),*[int(h.label.eq(c).sum()) for c in classes],
                        *[int(d.event_type.eq(t).sum()) for t in types]])
    v=np.array(vectors,dtype=float)
    totals=v.sum(axis=0)
    require((totals>0).all(),"Missing eligible class/source/type")
    ratios=np.array(cfg["ratios"],dtype=float)
    require(len(ratios)==3 and (ratios>0).all() and np.isclose(ratios.sum(),1),"Invalid ratios")
    rng=np.random.default_rng(cfg["seed"])
    best=None
    for _ in range(cfg["trials"]):
        a=rng.choice(3,len(names),p=ratios)
        if min(np.bincount(a,minlength=3))<2: continue
        counts=np.stack([v[a==i].sum(axis=0) for i in range(3)])
        if (counts[:,1:4]==0).any() or (counts[1:,5:8]==0).any() or (counts[:,8:]==0).any(): continue
        # Balance size, classes and human coverage; secondary balance group counts.
        error=(counts/totals-ratios[:,None])**2
        actual=np.array([counts[0,0],counts[1,4],counts[2,4]]) if cfg["human_only_evaluation"] else counts[:,0]
        effective_error=((actual/actual.sum()-ratios)**2).sum()
        score=float((error*np.array([4,2,2,2,2,2,2,2]+[1]*len(types))).sum()
                    + 4*effective_error + .15*((np.bincount(a,minlength=3)/len(names)-ratios)**2).sum())
        if best is None or score<best[0]: best=(score,a.copy())
    require(best is not None,"No valid grouped split; inspect data or increase trials")
    return dict(zip(names,[SPLITS[i] for i in best[1]])),best[0]

def build(root,cfg):
    root=Path(root)
    paths={}
    frames={}
    for sc in SCENARIOS:
        for mode in MODES:
            key=f"{sc}_{mode}"
            p=root/cfg["preprocessed"]/f"{key}_{cfg['revision']}.csv"
            paths[key]=p
            f=read(p,[UID,"KOL_name","post_id","post_url","comment_text_clean","label","label_source",f"text_{mode}"])
            require(len(f)==cfg["expected_rows"],f"{p}: unexpected row count")
            f["label"]=f.label.map(norm)
            f["label_source"]=f.label_source.map(norm)
            frames[key]=f
    ref=next(iter(frames.values()))
    for k,f in frames.items():
        require(f.index.equals(ref.index),f"{k}: inconsistent UIDs")
        for c in ("label","label_source"):
            require(f[c].equals(ref[c]),f"{k}: inconsistent {c}")
    require(ref.label.value_counts().to_dict()==cfg["expected_labels"],"Unexpected class counts")
    require(ref.label_source.value_counts().to_dict()==cfg["expected_source_counts"],"Unexpected label-source counts")
    paths["annotation"]=root/cfg["annotation"]
    paths["labels"]=root/cfg["labels"]
    ann=read(paths["annotation"],[UID,"event_id","event_type","KOL_name","post_id","post_url","comment_text_clean"])
    gold=read(paths["labels"],[UID,"label","label_source","gold_round"])
    require(ref.index.isin(ann.index).all() and ref.index.isin(gold.index).all(),"Missing metadata UID")
    ann=ann.loc[ref.index]
    gold=gold.loc[ref.index]
    require(gold.label.map(norm).equals(ref.label) and gold.label_source.map(norm).equals(ref.label_source),"Label mismatch")
    df=ref[["label","label_source"]].copy()
    for c in ("event_id","event_type","post_id"):
        df[c]=ann[c].str.strip()
    df["event_type"]=df.event_type.map(norm)
    df["kol_key"]=ann.KOL_name.map(norm)
    require((df[["event_id","event_type","post_id","kol_key"]]!="").all().all(),"Empty grouping metadata")
    require(df.post_id.str.fullmatch(r"\d+").all(),"Invalid annotation post_id (restore original IDs before split)")
    df["is_gold"]=gold.gold_round.str.strip().ne("")
    require(df.event_id.nunique()==cfg["expected_groups"],"Unexpected event count")
    df["group_id"]=group_components(df)
    df["reason"]=""
    def exclude(mask,reason):
        df.loc[mask & df.reason.eq(""),"reason"]=reason
    exclude(df.index.isin(cfg["quarantine_ids"]),"known_metadata_conflict")
    for k,f in frames.items():
        mode=k.rsplit("_",1)[1]
        exclude(f[f"text_{mode}"].map(norm).isin(["","#error!"]),"empty_or_error_any_variant")
        exclude(f.comment_text_clean.map(norm).isin(["","#error!"]),"empty_or_error_clean_text")
        # mismatch from stale exports should stop, except known quarantine
        mismatch=(f.KOL_name.map(norm)!=df.kol_key)|(f.post_id.str.strip()!=df.post_id)
        exclude(mismatch,"metadata_mismatch")
    # Protect exact normalized text across groups for raw and all 6 representations.
    # Keep all repetitions within one chosen group, preferring human labels.
    texts={"raw":ann.comment_text_clean.map(norm)}
    for k,f in frames.items():
        texts[k]=f["text_"+k.rsplit("_",1)[1]].map(norm)
    for k,series in texts.items():
        active=df[df.reason.eq("")].copy()
        active["text"]=series.loc[active.index]
        for _,d in active[active.text.ne("")].groupby("text",sort=True):
            if d.group_id.nunique()<2: continue
            rank=d.assign(human=d.label_source.eq("human").astype(int)).groupby("group_id").agg(h=("human","sum"),n=("human","size")).reset_index()
            winner=rank.sort_values(["h","n","group_id"],ascending=[False,False,True]).iloc[0].group_id
            exclude(df.index.isin(d.index[d.group_id.ne(winner)]),"cross_group_exact_duplicate")
    mapping,score=choose_groups(df,cfg)
    df["split"]=df.group_id.map(mapping)
    if cfg["human_only_evaluation"]:
        exclude(df.split.ne("train") & df.label_source.ne("human"),"llm_heldout")
    df["eligible"]=df.reason.eq("")
    validate(df,texts,cfg)
    output=root/cfg["output"]
    require(not output.exists(),f"{output} exists; freeze it or change config output version")
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=".split-",dir=output.parent))
    try:
        df.to_csv(tmp/"split_manifest.csv",encoding="utf-8-sig")
        df.groupby(["split","label","label_source","eligible"]).size().rename("n").reset_index().to_csv(tmp/"distribution.csv",index=False)
        df.groupby(["group_id","event_id","split"]).agg(rows=("label","size"),eligible=("eligible","sum")).reset_index().to_csv(tmp/"group_summary.csv",index=False)
        for k,f in frames.items():
            mode=k.rsplit("_",1)[1]
            dest=tmp/k;dest.mkdir()
            for split in SPLITS:
                idx=df.index[df.eligible & df.split.eq(split)]
                f.loc[idx,[f"text_{mode}","label"]].to_csv(dest/f"{split}.csv",encoding="utf-8-sig")
        report={"seed":cfg["seed"],"config":cfg,"objective":score,"rows":len(df),"groups":df.group_id.nunique(),
                "assigned":df.split.value_counts().to_dict(),"eligible":df[df.eligible].split.value_counts().to_dict(),
                "excluded":df.loc[~df.eligible,"reason"].value_counts().to_dict(),
                "eligible_ratios":df[df.eligible].split.value_counts(normalize=True).to_dict(),
                "eligible_gold":df[df.eligible & df.is_gold].split.value_counts().to_dict(),
                "input_sha256":{k:sha(p) for k,p in paths.items()},
                "manifest_sha256":sha(tmp/"split_manifest.csv"),"checks":"PASS"}
        (tmp/"audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True);raise
    return report

def validate(df,texts,cfg):
    require(df.index.is_unique and df.split.isin(SPLITS).all(),"Invalid assignment")
    for col in ("group_id","event_id","kol_key","post_id"):
        require(df.groupby(col).split.nunique().max()==1,f"Leakage: {col}")
    e=df[df.eligible]
    for s in SPLITS:
        d=e[e.split.eq(s)]
        require(set(d.label)==set(LABELS),f"Missing class in {s}")
        if s!="train" and cfg["human_only_evaluation"]:
            require(d.label_source.eq("human").all(),"LLM evaluation leakage")
    for k,t in texts.items():
        x=e[["split"]].assign(text=t.loc[e.index])
        require(x[x.text.ne("")].groupby("text").split.nunique().max()<=1,f"Text overlap: {k}")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default=".")
    p.add_argument("--config",default="configs/split.json")
    args=p.parse_args()
    root=Path(args.root).resolve()
    cfg=json.loads((root/args.config).read_text(encoding="utf-8"))
    print(json.dumps(build(root,cfg),indent=2,ensure_ascii=False))
if __name__=="__main__":
    main()
