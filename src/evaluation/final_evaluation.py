"""IE403 v1. Run from repository root. Only 'evaluate' can start Test inference."""
import argparse
import hashlib
import json
import shutil
import sys
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import ConfusionMatrixDisplay

from src.config import PROJECT_ROOT as ROOT, load_config
from src.evaluation.diagnostic_data import indexed, align
from src.evaluation.metrics import evaluate_predictions, validate_labels, verify_split_audit

PLAN = ROOT / "configs/final_evaluation.json"
SPEC = json.loads(PLAN.read_text(encoding="utf8"))
CFG = load_config("configs/diagnostics_config.yaml")
BASE = Path(CFG["paths"]["splits_dir"])
OUT = ROOT / "reports/final_evaluation"
LOCK = OUT / "model_freeze.json"
RUN = OUT / "test_run.json"
CACHE = OUT / "cache"
LABELS = ["negative", "neutral", "positive"]
PRIMARY = "phobert_sc1"
LLM = "gemini-3.8-flash"
COUNTS = {"train": {"human": 4706, LLM: 1799}, "validation": {"human": 1101},
          "test": {"human": 1353}}
SC = ("sc1", "sc3", "sc4")
VIEWS = {f"{family}_{s}": Path(CFG["paths"][f"{s}_{family}_dir"])
         for family in ("svm", "phobert") for s in SC}
CPU = {n: ROOT / f"models/baselines/{n}.joblib"
       for n in ("dummy_majority", "dummy_stratified", "sc1_linear_svm_default")}
CPU.update({f"svm_{s}": ROOT / f"models/svm/{s}_svm_best.joblib" for s in SC})
PHO = {f"phobert_{s}": ROOT / f"models/phobert/{s}/best_single_seed" for s in SC}
PHO.update({f"seed_{s}": ROOT / f"models/phobert/sc1/seed_{s}" for s in (42,100,2026)})
EXPECTED = dict(dummy_majority=.2177, dummy_stratified=.3334,
                sc1_linear_svm_default=.4330, ensemble_sc1=.5457)
EXPECTED.update({f"svm_{s}": SPEC["svm"][s][1] for s in SC})
for name, folder in PHO.items():
    EXPECTED[name] = SPEC["checkpoints"][folder.relative_to(ROOT).as_posix()]["val_macro_f1"]


def require(ok, error):
    if not ok:
        raise ValueError(str(error))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def source(folder):
    choices = [ROOT / "data/preprocessed" / (folder.name + suffix)
               for suffix in ("_9442.csv", "_9442_1.csv")]
    return next((p for p in choices if p.is_file()), choices[0])


def inventory():
    files = [PLAN, BASE/"audit.json", BASE/"split_manifest.csv",
             ROOT/"configs/final_model_config.yaml", ROOT/"configs/diagnostics_config.yaml",
             ROOT/"src/config.py", ROOT/"src/models/phobert_utils.py",
             ROOT/"src/evaluation/metrics.py", ROOT/"src/evaluation/diagnostic_data.py",
             ROOT/"src/models/predict_frozen.py", Path(__file__).resolve(), *CPU.values()]
    for folder in VIEWS.values():
        files.extend([source(folder), folder/"train.csv", folder/"validation.csv"])
    for folder in PHO.values():
        files.extend([folder/"model_state.pt", folder/"checkpoint_meta.json",
                      folder/"tokenizer_config.json", folder/"vocab.txt", folder/"bpe.codes"])
        files.extend(p for p in folder.glob("*") if p.is_file() and not p.name.startswith("."))
    missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file() or not p.stat().st_size]
    require(not missing, "Missing/empty files:\n" + "\n".join(missing))
    return sorted(set(files))


def snapshot():
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in inventory()}


def check_metadata():
    proposal = yaml.safe_load((ROOT/"configs/final_model_config.yaml").read_text(encoding="utf8"))
    require(proposal == SPEC["proposal"] and CFG["labels"]["order"] == LABELS, "Plan changed")
    for name,path in CPU.items():
        blob = hashlib.sha1(b"blob " + str(path.stat().st_size).encode() + b"\0" + path.read_bytes()).hexdigest()
        require(blob==SPEC["joblib_git_blobs"][name], f"Restore {path} from {SPEC['commit']}")
    for name, folder in PHO.items():
        meta = read(folder/"checkpoint_meta.json")
        require(meta == SPEC["checkpoints"][folder.relative_to(ROOT).as_posix()], name)
        require((folder/"model_state.pt").stat().st_size > 100000000, f"Stub checkpoint {name}")


def manifest():
    audit = verify_split_audit(str(BASE/"audit.json"))
    path = BASE/"split_manifest.csv"
    require(audit["manifest_sha256"] == digest(path), "Manifest SHA256 mismatch")
    require(audit.get("seed") == 42 and audit.get("human_only_evaluation", True) is True, "Audit policy")
    full = indexed(path)
    require(len(full)==9442 and full.eligible.str.lower().isin(["true","false"]).all(), "Manifest v1")
    active = full[full.eligible.str.lower()=="true"]
    require(set(active.split)==set(COUNTS), "Unknown split")
    parts = {}
    for part, expected in COUNTS.items():
        rows = active[active.split==part].copy()
        require(rows.label_source.value_counts().to_dict()==expected, f"{part}: sources")
        parts[part] = rows
    for a,b in combinations(parts,2):
        for key in ["group_id","event_id","post_id","kol_key"]:
            x,y = [parts[s][key].str.strip().str.casefold() for s in (a,b)]
            require(not (set(x) & set(y)) and "" not in set(x) | set(y), f"{a}/{b}: {key}")
    return full,parts


def inputs(part, meta):
    truth = validate_labels(meta.label, LABELS)
    require(set(truth)==set(LABELS), f"{part}: missing class")
    views = {}
    for name, folder in VIEWS.items():
        path = folder/f"{part}.csv"
        text = "text_"+name.split("_")[0]
        original = indexed(path)
        df = align(original, meta.index, path)
        raw = indexed(source(folder))
        require(len(raw)==9442 and meta.index.isin(raw.index).all(), source(folder))
        raw = raw.loc[meta.index]
        for data in (df,raw):
            require(validate_labels(data.label,LABELS).eq(truth).all(), f"{path}: label")
            if "label_source" in data:
                require(data.label_source.eq(meta.label_source).all(), f"{path}: source")
        require("label_source" in raw and df[text].eq(raw[text]).all(), f"{path}: preprocessing")
        require(not df[text].str.strip().isin(["","#ERROR!"]).any(), f"{path}: invalid text")
        views[name] = original[text]
    return truth,views


def cpu_model(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(CPU[name])
    require(list(model.classes_)==LABELS, name+" classes")
    if name.startswith("dummy"):
        require(model.strategy==("stratified" if name.endswith("stratified") else "most_frequent"), name)
        if name.endswith("stratified"):
            require(model.random_state==42, name)
    else:
        vec,clf = model.named_steps["tfidf"],model.named_steps["clf"]
        params = dict(kernel="linear", ngram_range=list(vec.ngram_range), min_df=vec.min_df,
                      sublinear_tf=vec.sublinear_tf, lowercase=vec.lowercase, C=clf.C,
                      class_weight=clf.class_weight, max_iter=clf.max_iter, vocab_size=len(vec.vocabulary_))
        require(type(clf).__name__=="LinearSVC" and clf.random_state==42,name)
        if name.startswith("svm_"):
            require(params==SPEC["svm"][name[-3:]][0], f"{name}: {params}")
        else:
            require(clf.C==1 and clf.class_weight is None and vec.ngram_range==(1,1)
                    and not vec.sublinear_tf and vec.lowercase, name)
    return model


def probabilities(folder, texts):
    import torch
    from src.models.phobert_utils import PhoBERTClassifier, PhoBERTDataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, meta = PhoBERTClassifier.load_checkpoint(str(folder), device)
    data = PhoBERTDataset(texts.tolist(), None, tok, max_length=meta["max_seq_length"])
    blocks = []
    with torch.inference_mode():
        for batch in torch.utils.data.DataLoader(data,batch_size=16,shuffle=False):
            logits = model(**{k:v.to(device) for k,v in batch.items()})
            blocks.append(torch.softmax(logits,dim=-1).cpu().numpy())
    result = np.concatenate(blocks)
    require(result.shape==(len(texts),3) and np.isfinite(result).all(), folder)
    return pd.DataFrame(result,index=texts.index,columns=LABELS)


def predict(views, cache=False, run=None):
    idx = views[PRIMARY].index
    preds = pd.DataFrame(index=idx)
    seeds = []
    for name in [*CPU,*PHO]:
        print("Processing",name,flush=True)
        path = CACHE/(name+".json")
        if cache and path.exists():
            obj = read(path)
            require(obj["run"]==run and obj["ids"]==idx.tolist(), path)
            values = obj["values"]
        else:
            if name in CPU:
                x = views.get(name,views["svm_sc1"])
                values = pd.Series(cpu_model(name).predict(x.tolist()),index=x.index).loc[idx].tolist()
            else:
                frame = probabilities(PHO[name],views.get(name,views[PRIMARY]))
                values = align(frame,idx,name).values.tolist()
            if cache:
                save(path,dict(run=run,ids=idx.tolist(),values=values))
        if name in CPU:
            preds[name] = values
        else:
            scores = np.asarray(values,dtype=np.float32)
            require(scores.shape==(len(idx),3) and np.isfinite(scores).all(),name)
            if name.startswith("seed_"):
                seeds.append(scores)
            preds[name] = np.array(LABELS)[scores.argmax(axis=1)]
    preds["ensemble_sc1"] = np.array(LABELS)[np.mean(seeds,axis=0).argmax(axis=1)]
    return preds


def freeze():
    require(not LOCK.exists() and not RUN.exists(), "Freeze exists. Use verify.")
    files = snapshot()
    check_metadata()
    _,parts = manifest()
    inputs("train",parts["train"])
    truth,views = inputs("validation",parts["validation"])
    pred = predict(views)
    scores = {}
    for name, expected in EXPECTED.items():
        score = evaluate_predictions(truth,pred.loc[truth.index,name],name,LABELS)["summary"]["macro_f1"]
        require(abs(score-expected)<.000051, f"{name}: validation {score} vs {expected}")
        scores[name] = score
    require(files==snapshot(), "Files changed during freeze")
    save(LOCK,dict(status="frozen_before_test",utc=datetime.now(timezone.utc).isoformat(),
                   plan=SPEC,primary=PRIMARY,comparison="svm_sc4",supplementary="ensemble_sc1",
                   validation=scores,sha256=files,python=sys.version,
                   versions={k:version(k) for k in ["torch","transformers","scikit-learn","numpy","pandas"]}))
    print("FROZEN",digest(LOCK))


def verify():
    lock = read(LOCK)
    require(lock["sha256"]==snapshot() and lock["plan"]==SPEC and lock["primary"]==PRIMARY,
            "Frozen files changed. Restore originals.")
    for k,v in lock["versions"].items():
        require(version(k)==v, f"Restore {k}=={v}")
    print("VERIFIED",digest(LOCK))
    return lock


def evaluate(resume):
    verify()
    require(read(ROOT/"models/frozen_sc1/package_checked.json")["freeze"]==digest(LOCK), "Run package first")
    _,parts = manifest()
    meta = parts["test"]
    require(resume==RUN.exists(), "Existing run requires resume. First run requires evaluate.")
    files = {k:digest(v/"test.csv") for k,v in VIEWS.items()}
    truth,views = inputs("test",meta)
    require(files=={k:digest(v/"test.csv") for k,v in VIEWS.items()}, "Test files changed")
    binding = dict(freeze=digest(LOCK),files=files)
    if resume:
        state = read(RUN)
        require(state["binding"]==binding and state["status"]=="running","Already scored or inputs changed")
    else:
        CACHE.mkdir(exist_ok=False)
        state = dict(status="running",binding=binding,counts=COUNTS,
                     overlap="PASS: group_id, event_id, post_id, kol_key",n=len(meta))
        with RUN.open("x") as f:
            json.dump(state,f)
    pred = align(predict(views,True,binding),truth.index,"predictions")
    pred.insert(0,"group_id",meta.group_id)
    pred.insert(0,"y_true",truth)
    tmp = OUT/"predictions.tmp"
    pred.to_csv(tmp,encoding="utf-8-sig")
    tmp.replace(OUT/"predictions.csv")
    state.update(status="complete",predictions_sha256=digest(OUT/"predictions.csv"))
    save(RUN,state)
    report()


def bootstrap(df,a,b):
    # Paired cluster bootstrap. Each draw keeps all comments of each sampled group.
    codes,groups = pd.factorize(df.group_id)
    require(len(groups)>1,"Need at least two groups")
    weights = np.random.default_rng(42).multinomial(len(groups),np.full(len(groups),1/len(groups)),1000)
    def scores(name):
        cm = np.zeros((len(groups),3,3),int)
        encode = {v:i for i,v in enumerate(LABELS)}
        np.add.at(cm,(codes,df.y_true.map(encode).values,df[name].map(encode).values),1)
        m = np.einsum("ng,gij->nij",weights,cm)
        den = m.sum(1)+m.sum(2)
        return (2*np.diagonal(m,axis1=1,axis2=2)/np.maximum(den,1)).mean(1)
    diff = scores(a)-scores(b)
    return np.quantile(diff,[.025,.975])


def report():
    state = read(RUN)
    path = OUT/"predictions.csv"
    require(state["status"]=="complete" and state["binding"]["freeze"]==digest(LOCK)
            and state["predictions_sha256"]==digest(path),"Incomplete or changed run")
    df = indexed(path)
    val = read(LOCK)["validation"]
    rows,classes = [],[]
    for name in val:
        if name.startswith("seed_"):
            continue
        result = evaluate_predictions(df.y_true,df[name],name,LABELS)
        row = result["summary"]
        rows.append(dict(**row,validation_macro_f1=val[name],test_minus_validation=row["macro_f1"]-val[name]))
        classes.extend(result["per_class"])
        cm = result["confusion_matrix"]
        pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/f"{name}_counts.csv")
        norm = cm/cm.sum(axis=1,keepdims=True)
        plot = ConfusionMatrixDisplay(norm,display_labels=LABELS).plot(cmap="Blues",values_format=".2f")
        plot.ax_.set_title(name)
        plot.figure_.savefig(OUT/f"{name}.png",bbox_inches="tight",dpi=150)
        plt.close(plot.figure_)
    table = pd.DataFrame(rows).set_index("model").sort_values("macro_f1",ascending=False,kind="stable")
    table.to_csv(OUT/"test_summary.csv")
    pd.DataFrame(classes).to_csv(OUT/"per_class.csv",index=False)
    scores = table.macro_f1
    pairs = [("primary",PRIMARY,"svm_sc4"),("top_two",*scores.index[:2]),
             ("best_single_vs_svm",scores.filter(regex="^phobert_").idxmax(),
              scores.filter(regex="^svm_").idxmax())]
    ablation = []
    for family in ("svm","phobert"):
        for a,b in [("sc3","sc1"),("sc4","sc3")]:
            x,y = family+"_"+a,family+"_"+b
            ablation.append(dict(model=family,contrast=a+" - "+b,delta=scores[x]-scores[y]))
    pd.DataFrame(ablation).to_csv(OUT/"ablation.csv",index=False)
    stats = []
    for kind,a,b in pairs:
        lo,hi = bootstrap(df,a,b)
        stats.append(dict(comparison=kind,a=a,b=b,delta=scores[a]-scores[b],low95=lo,high95=hi,
                          groups=df.group_id.nunique()))
    pd.DataFrame(stats).to_csv(OUT/"paired_bootstrap.csv",index=False)
    lines = ["# Đánh giá cuối cùng", "",
             f"Test gồm {len(df)} mẫu Human thuộc {df.group_id.nunique()} nhóm. "
             f"PhoBERT SC1 đã chốt đạt Macro-F1 {scores[PRIMARY]:.4f}, "
             f"chênh {scores[PRIMARY]-val[PRIMARY]:+.4f} so với Validation. "
             f"Đứng đầu bảng Test là {scores.index[0]} ({scores.iloc[0]:.4f}). Giữ nguyên mô hình đã khóa.",
             "", "| Mô hình | Val F1 macro | Test F1 macro | F1 weighted | Accuracy |",
             "|---|---:|---:|---:|---:|"]
    for k,r in table.iterrows():
        lines.append(f"| {k} | {val[k]:.4f} | {r.macro_f1:.4f} | {r.weighted_f1:.4f} | {r.accuracy:.4f} |")
    lines += ["","## Tác động của tiền xử lý",""]
    lines += [f"- {r['model']} {r['contrast']} đạt Δ Macro-F1 {r['delta']:+.4f}." for r in ablation]
    lines += ["","Các cấu hình được tối ưu riêng nên chênh lệch còn chịu ảnh hưởng của siêu tham số.",
              "","## So sánh bắt cặp",""]
    for r in stats:
        lines.append(f"- {r['a']} trừ {r['b']} đạt {r['delta']:+.4f}, KTC 95% [{r['low95']:+.4f}, {r['high95']:+.4f}].")
    lines += ["","Bootstrap 1.000 lần theo group_id, seed 42. Ít nhóm có thể làm khoảng ước lượng thiếu ổn định. "
              "Hai cặp xác định theo thứ hạng Test chỉ dùng để thăm dò. Khoảng chứa 0 chưa cho thấy chênh lệch rõ.",
              "","Khoảng cách giữa các tập có thể phản ánh khác biệt KOL. Cần lưu ý nguy cơ học theo sự kiện, "
              "tên riêng, lỗi cảm xúc hàm ẩn và khả năng nhận diện bình luận ngược chiều thấp trên Validation. "
              "Không giả định đầu vào PhoBERT đã tách từ ghép."]
    (OUT/"final_report.md").write_text("\n".join(lines),encoding="utf8")
    print(table.to_string())


def package():
    verify()
    dest = ROOT/"models/frozen_sc1"
    require(not dest.exists(),dest)
    from transformers import AutoConfig
    from src.models.predict_frozen import predict as offline
    config = AutoConfig.from_pretrained(SPEC["proposal"]["primary"]["model"])
    shutil.copytree(PHO[PRIMARY],dest)
    config.save_pretrained(str(dest))
    shutil.copy2(ROOT/"src/models/predict_frozen.py",dest)
    _,parts = manifest()
    truth,views = inputs("validation",parts["validation"])
    text = views[PRIMARY].loc[truth.index].tolist()
    score = evaluate_predictions(truth,offline(dest,text),PRIMARY,LABELS)["summary"]["macro_f1"]
    require(abs(score-EXPECTED[PRIMARY])<.000051,"Offline package failed Validation")
    shutil.copy2(CPU["svm_sc4"],dest)
    shutil.copy2(LOCK,dest)
    shutil.copy2(ROOT/"docs/final_evaluation.md",dest/"README.md")
    save(dest/"package_checked.json",dict(validation=score,freeze=digest(LOCK)))
    print(dest)


def events(window, prepared):
    verify()
    require(read(RUN)["status"]=="complete" and read(RUN)["binding"]["freeze"]==digest(LOCK),"Test incomplete")
    data = indexed(window)
    require(len(data)==19990 and data.event_id.str.strip().ne("").all(),"Window IDs/events")
    days = pd.to_numeric(data.cmt_days_from_T)
    require(days.isin(range(15)).all(),"Outside T0–T14")
    full,_ = manifest()
    ref = align(indexed(source(VIEWS[PRIMARY])),full.index,"SC1 reference")
    require(ref.index.isin(data.index).all(), "Missing labeled IDs")
    require(ref.label_source.eq(full.label_source).all() and
            ref.label_source.value_counts().to_dict()=={"human":7405,LLM:2037},"Source mismatch")
    original = validate_labels(ref.label,LABELS)
    require(original.eq(validate_labels(full.label,LABELS)).all(),"Label mismatch")
    if prepared:
        x = align(indexed(prepared),data.index,prepared).text_phobert
    else:
        x = data.comment_text_clean.str.normalize("NFC").str.replace(r"https?://\S+|www\.\S+"," ",regex=True)
        x = x.str.replace(r"\s+"," ",regex=True).str.strip()
    mismatch = x.loc[ref.index].ne(ref.text_phobert)
    if mismatch.any():
        mismatch[mismatch].rename("mismatch").to_csv(OUT/"sc1_mismatch.csv")
        raise ValueError(f"{mismatch.sum()} SC1 mismatches. Supply verified --prepared CSV.")
    ids = data.index[~data.index.isin(ref.index)]
    require(len(ids)==10548 and not x.loc[ids].str.strip().isin(["","#ERROR!"]).any(),"Invalid unlabeled data")
    output = ROOT/"data/features/comments_t0_t14_sentiment.csv"
    output.parent.mkdir(parents=True,exist_ok=True)
    require(not output.exists(), output)
    frame = data[["event_id","cmt_days_from_T"]+[k for k in ("event_type","post_id","kol_key","KOL_name","commenter_id","like_count","reply_count") if k in data]].copy()
    frame["label"] = original
    frame["label_source"] = ref.label_source
    frame["metadata_review"] = frame.index.isin(["CMT_12609","CMT_08551","CMT_12982"])
    probs = probabilities(PHO[PRIMARY],x.loc[ids])
    frame.loc[ids,"label"] = probs.idxmax(axis=1)
    frame.loc[ids,"label_source"] = "model_phobert_sc1"
    frame.loc[ids,"model_score"] = probs.max(axis=1)
    require(frame.loc[ref.index,"label"].eq(original).all() and frame.label.isin(LABELS).all(),"Invalid merge")
    frame.to_csv(output,encoding="utf-8-sig")
    print(output,frame.label_source.value_counts())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["check","freeze","verify","package","evaluate","resume","report","events"])
    parser.add_argument("--window",type=Path)
    parser.add_argument("--prepared",type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.task=="check":
        inventory()
        check_metadata()
        _,parts = manifest()
        for s in ("train","validation"):
            inputs(s,parts[s])
        print("PASS: inventory, metadata, Train/Validation. Test CSV not opened.")
    elif args.task=="events":
        require(args.window,"Provide --window")
        events(args.window,args.prepared)
    elif args.task in ("evaluate","resume"):
        evaluate(args.task=="resume")
    else:
        {"freeze":freeze,"verify":verify,"package":package,"report":report}[args.task]()


if __name__=="__main__":
    main()
