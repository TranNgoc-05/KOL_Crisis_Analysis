"""Prepare and summarize Model diagnostics validation-only follow-up.
From project root:
  python scripts/summarize_diagnostics.py prepare
  python scripts/summarize_diagnostics.py summarize
Requires pandas, numpy, scikit-learn. Does not read test.csv or train PhoBERT.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

ERROR_CATEGORIES = [
    "sarcasm", "slang_typo", "emoji", "missing_context", "mixed_target",
    "preprocessing_distortion", "implicit_sentiment", "label_ambiguity", "other_unclear",
]
KEYWORD_CATEGORIES = [
    "target_kol", "other_public_figure", "other_person_or_tag", "ordinary_word", "unclear",
]
LABELS = ["negative", "neutral", "positive"]
SC4 = "sc4_emoji_visolex_svm"

def save(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")

def to_review(frame):
    # Prevent CSV formula interpretation in common spreadsheet apps.
    frame = frame.copy()
    for c in frame.select_dtypes(include=["object", "string"]):
        frame[c] = frame[c].map(
            lambda x: "'" + x if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")) else x
        )
    return frame

def prepare(root, out, force=False):
    out.mkdir(parents=True, exist_ok=True)
    review_files = ["manual_error_review.csv", "keyword_context_review.csv"]
    if not force and any((out / p).exists() for p in review_files):
        raise SystemExit("Review file already exists. Preserve your annotations and use summarize. Use --force only if you intend to replace them.")
    split = root / "data/splits/v1"
    manifest_path = split / "split_manifest.csv"
    m = pd.read_csv(manifest_path, dtype={"sample_uid": str})
    audit = json.loads((split / "audit.json").read_text(encoding="utf-8"))
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != audit["manifest_sha256"]:
        raise ValueError("Manifest SHA256 differs from audit.json.")
    if m.sample_uid.duplicated().any() or not m.eligible.isin([True, False]).all():
        raise ValueError("Invalid manifest ID or eligibility.")
    # Test split metadata only: count existing exclusions, never read test examples or labels.
    count = m.groupby(["eligible", "split", "label_source", "reason"], dropna=False).size().rename("n").reset_index()
    save(count, out / "label_source_audit.csv")
    llm = m[m.label_source.eq("gemini-3.8-flash")]
    llm_rows = [{"status": "all_before_eligibility", "n": len(llm)},
                {"status": "eligible_train", "n": int((llm.eligible & llm.split.eq("train")).sum())}]
    llm_rows += [{"status": str(reason), "n": int(n)} for reason, n in llm.loc[~llm.eligible].reason.value_counts().items()]
    save(pd.DataFrame(llm_rows), out / "llm_reconciliation.csv")

    active = m[m.eligible & m.split.isin(["train", "validation"])]
    a, b = [active[active.split.eq(s)] for s in ["train", "validation"]]
    overlap = [{"field": c, "train_unique": a[c].nunique(), "validation_unique": b[c].nunique(),
                "overlap_count": len(set(a[c].dropna()) & set(b[c].dropna()))}
               for c in ["group_id", "event_id", "post_id", "kol_key"]]
    save(pd.DataFrame(overlap), out / "train_validation_overlap.csv")

    tables = root / "reports/tables"
    diag = tables / "diagnostics"
    kw = json.loads((diag / "svm_sc4_kol_leakage_audit.json").read_text(encoding="utf-8"))
    terms = sorted({hit["feature"] for hit in kw["hits"]})
    hit_metadata = {h["feature"]: (h["class"], h["rank"]) for h in kw["hits"]}
    aligned = pd.read_csv(root / "reports/error_analysis/val_all_model_predictions_aligned.csv")
    if set(aligned.sample_uid) != set(b.sample_uid):
        raise ValueError("Validation IDs differ between results and manifest.")
    check = aligned.merge(b[["sample_uid", "label", "event_type"]], on="sample_uid", validate="one_to_one")
    if not (check.y_true.eq(check.label) & check.event_type_x.eq(check.event_type_y)).all():
        raise ValueError("Validation labels or events do not match.")
    original = root / "data/preprocessed" / (SC4 + "_9442.csv")
    raw = None
    if original.exists():
        raw = pd.read_csv(original, usecols=["sample_uid", "comment_text_clean"])
        raw = raw[raw.sample_uid.isin(active.sample_uid)]
        if raw.sample_uid.duplicated().any():
            raise ValueError("Duplicate IDs in preprocessed comments.")
    an = TfidfVectorizer().build_analyzer()
    reviews, stats, splits = [], [], {}
    for s in ["train", "validation"]:
        frame = pd.read_csv(split / SC4 / f"{s}.csv")
        expected = active[active.split.eq(s)]
        if set(frame.sample_uid) != set(expected.sample_uid):
            raise ValueError(f"SC4 {s} IDs differ from manifest.")
        frame = frame.merge(expected[["sample_uid", "label", "kol_key", "event_id", "event_type"]].rename(columns={"label":"manifest_label"}), on="sample_uid", validate="one_to_one")
        if not frame.label.eq(frame.manifest_label).all():
            raise ValueError(f"SC4 {s} label mismatch.")
        frame["text_svm"] = frame.text_svm.fillna("")
        splits[s] = frame
        toks = frame.text_svm.map(an)
        for t in terms:
            hit = frame[toks.map(lambda seq: t in seq)].copy()
            counts = hit.kol_key.value_counts()
            stats.append({"split": s, "feature": t, "n_documents": len(hit),
                          "n_kols": int(hit.kol_key.nunique()),
                          "most_common_kol": counts.index[0] if len(counts) else "",
                          "n_most_common_kol": int(counts.iloc[0]) if len(counts) else 0})
            hit = hit[["sample_uid", "kol_key", "event_id", "event_type", "label", "text_svm"]]
            hit.insert(0, "feature", t)
            hit.insert(1, "split", s)
            hit["svm_high_weight_class"], hit["rank"] = hit_metadata[t]
            reviews.append(hit)
    context = pd.concat(reviews, ignore_index=True)
    if raw is not None:
        context = context.merge(raw, on="sample_uid", how="left", validate="many_to_one")
    context["review_category"] = ""
    context["review_notes"] = ""
    save(to_review(context), out / "keyword_context_review.csv")
    save(pd.DataFrame(stats), out / "keyword_context_counts.csv")

    sample = pd.read_csv(root / "reports/error_analysis/val_error_sample_for_manual_coding.csv")
    if not set(sample.sample_uid).issubset(set(b.sample_uid)) or sample.sample_uid.duplicated().any():
        raise ValueError("Invalid error review sample.")
    sample["reviewer"] = ""
    save(to_review(sample), out / "manual_error_review.csv")

    # Sensitivity test: deliberately remove the suspect unigram features.
    # It is not a production masking rule and does not modify any checkpoint or split.
    tr, va = splits["train"], splits["validation"]
    baseline = json.loads((tables / "svm_best_hyperparams.json").read_text(encoding="utf-8"))["sc4"]
    hp = baseline["best_params"]
    reg = []
    for name, excluded in [("baseline", []), ("three_name_tokens", [x for x in ["jack","ngân","phương"] if x in terms]), ("all_flagged_tokens", terms)]:
        vec = TfidfVectorizer(ngram_range=tuple(hp["ngram_range"]), min_df=hp["min_df"],
            sublinear_tf=hp["sublinear_tf"], lowercase=hp.get("lowercase", True), stop_words=excluded or None)
        X, V = vec.fit_transform(tr.text_svm), vec.transform(va.text_svm)
        svm = LinearSVC(C=hp["C"], class_weight=hp["class_weight"], random_state=int(audit["seed"]), max_iter=hp.get("max_iter",3000))
        svm.fit(X, tr.label)
        trf = f1_score(tr.label, svm.predict(X), labels=LABELS, average="macro")
        pred = svm.predict(V)
        vf = f1_score(va.label, pred, labels=LABELS, average="macro")
        row = dict(strategy=name, excluded_features="|".join(excluded), train_macro_f1=trf,
            val_macro_f1=vf, train_val_gap=trf-vf, delta_vs_reported_baseline=vf-float(baseline["val_macro_f1"]))
        row.update({f"f1_{k}": v for k,v in zip(LABELS, f1_score(va.label, pred, labels=LABELS, average=None))})
        reg.append(row)
    reg = pd.DataFrame(reg)
    save(reg, out / "svm_keyword_sensitivity.csv")
    print(reg.to_string(index=False))
    if abs(reg.iloc[0].val_macro_f1 - float(baseline["val_macro_f1"])) > 0.0001:
        print("WARNING: refit baseline differs from Phase 3; interpret results within this run only.")
    print(f"{len(sample)} error samples; {len(context)} (feature, comment) occurrences. Review files prepared in {out}.")

def summarize(out):
    specs = [
        ("manual_error_review.csv","manual_error_category","manual_notes",ERROR_CATEGORIES,["error_group"]),
        ("keyword_context_review.csv","review_category","review_notes",KEYWORD_CATEGORIES,["split","feature"]),
    ]
    incomplete = []
    for file, cat, note, allowed, groups in specs:
        frame = pd.read_csv(out / file, keep_default_na=False)
        values = frame[cat].astype(str).str.strip()
        valid = values.isin(allowed)
        frame["review_status"] = valid.map({True:"reviewed",False:"pending"})
        frame["category_for_summary"] = values.where(valid,"pending")
        print(f"{FILE_LABELS[file]}: {int(valid.sum())}/{len(frame)} reviewed")
        detail = frame.groupby(groups+["category_for_summary"],dropna=False).size().rename("n").reset_index()
        detail["pct_in_group"] = detail.n / detail.groupby(groups).n.transform("sum") * 100
        save(detail,out / file.replace("_review.csv","_summary.csv"))
        if not valid.all(): incomplete.append(file)
    if incomplete:
        print("Pending review:", ", ".join(incomplete))
    else:
        print("All categories are valid. Notes are optional.")

FILE_LABELS={"manual_error_review.csv":"Error coding","keyword_context_review.csv":"Keyword context"}
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step",choices=["prepare","summarize"])
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--force",action="store_true")
    args = parser.parse_args()
    root=args.root.resolve()
    out=root/"reports/robustness_analysis"
    prepare(root,out,args.force) if args.step=="prepare" else summarize(out)
