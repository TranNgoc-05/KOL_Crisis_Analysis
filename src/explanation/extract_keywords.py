"""
Linear SVM Top Keyword Extraction & KOL Name Leakage Audit.
Extracts top-weighted TF-IDF features per sentiment class from a saved LinearSVC Pipeline
and verifies that no KOL proper names leak into the top decision features.

CLI usage (from project root):
    python -m src.explanation.extract_keywords --config configs/diagnostics_config.yaml
"""

import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.diagnostic_data import read_split
from src.config import load_config


def detect_metadata_col(
    df: pd.DataFrame,
    candidates: List[str],
    explicit: Optional[str] = None,
) -> Optional[str]:
    """Find a metadata column from explicit name or candidate list (case-insensitive)."""
    if explicit and explicit in df.columns:
        return explicit
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _build_kol_token_set(
    dfs: List[pd.DataFrame],
    kol_col: Optional[str],
    extra_aliases: Optional[List[str]] = None,
) -> List[str]:
    """Collect normalized KOL names and meaningful name tokens (>=4 chars) for leakage checking."""
    terms = set()
    if kol_col:
        for df in dfs:
            if kol_col in df.columns:
                for val in df[kol_col].dropna().astype(str).unique():
                    clean = re.sub(r"\s+", " ", val.strip().lower())
                    if len(clean) >= 3:
                        terms.add(clean)
                        terms.add(clean.replace(" ", "_"))
                        parts = [p for p in re.split(r"[\s_\-/]+", clean) if len(p) >= 4]
                        for p in parts:
                            terms.add(p)
    for alias in (extra_aliases or []):
        clean = alias.strip().lower()
        if len(clean) >= 3:
            terms.add(clean)
            terms.add(clean.replace(" ", "_"))
    return sorted(terms)


def extract_svm_top_keywords(
    model_path: str,
    top_k: int = 25,
    leakage_top_k: int = 50,
    kol_terms: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Extract top-k positively weighted features for each class from a saved SVM Pipeline
    (TfidfVectorizer + LinearSVC) and run a KOL-name leakage check on top `leakage_top_k`.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"SVM model not found at {model_path}")

    pipe = joblib.load(model_path)
    vectorizer = None
    clf = None

    if hasattr(pipe, "named_steps"):
        for _, step in pipe.named_steps.items():
            if hasattr(step, "get_feature_names_out"):
                vectorizer = step
            if hasattr(step, "coef_") and hasattr(step, "classes_"):
                clf = step
    if vectorizer is None or clf is None:
        raise ValueError(
            f"Expected sklearn Pipeline with vectorizer and linear classifier in {model_path}"
        )

    feature_names = vectorizer.get_feature_names_out()
    classes = list(clf.classes_)
    coef = clf.coef_
    if coef.ndim == 1:
        coef = np.vstack([-coef, coef])

    rows = []
    leakage_hits = []
    kol_terms = kol_terms or []

    for cls_idx, cls_name in enumerate(classes):
        weights = coef[cls_idx]
        sorted_idx = np.argsort(weights)[::-1]

        for rank, feat_idx in enumerate(sorted_idx[:top_k], start=1):
            term = str(feature_names[feat_idx])
            rows.append(
                {
                    "class": str(cls_name),
                    "rank": rank,
                    "feature": term,
                    "weight": round(float(weights[feat_idx]), 5),
                }
            )

        for rank, feat_idx in enumerate(sorted_idx[:leakage_top_k], start=1):
            term_lower = str(feature_names[feat_idx]).lower()
            matched = [
                k for k in kol_terms
                if (term_lower == k) or (len(k) >= 4 and re.search(rf"\b{re.escape(k)}\b", term_lower))
            ]
            if matched:
                leakage_hits.append(
                    {
                        "class": str(cls_name),
                        "rank": rank,
                        "feature": str(feature_names[feat_idx]),
                        "weight": round(float(weights[feat_idx]), 5),
                        "matched_kol_terms": matched,
                    }
                )

    kw_df = pd.DataFrame(rows)
    audit_report = {
        "model_path": model_path,
        "vocab_size": int(len(feature_names)),
        "classes": [str(c) for c in classes],
        "leakage_check_top_k": int(leakage_top_k),
        "n_kol_terms_checked": int(len(kol_terms)),
        "n_leakage_hits": int(len(leakage_hits)),
        "status": "NO_MATCH_IN_TOP_K" if not leakage_hits else "REVIEW_POTENTIAL_LEAKAGE",
        "hits": leakage_hits,
    }
    return kw_df, audit_report


def plot_top_keywords(kw_df: pd.DataFrame, output_path: str, top_n_plot: int = 15) -> None:
    """Plot horizontal bar charts of top Linear SVM keywords for Negative, Neutral, Positive."""
    classes = [c for c in ["negative", "neutral", "positive"] if c in kw_df["class"].unique()]
    if not classes:
        classes = list(kw_df["class"].unique())

    colors = {"negative": "#c0392b", "neutral": "#7f8c8d", "positive": "#27ae60"}
    fig, axes = plt.subplots(1, len(classes), figsize=(5.4 * len(classes), 6.2), squeeze=False)

    for idx, cls_name in enumerate(classes):
        ax = axes[0, idx]
        sub = kw_df[kw_df["class"] == cls_name].head(top_n_plot).iloc[::-1]
        ax.barh(sub["feature"], sub["weight"], color=colors.get(cls_name, "#2980b9"), alpha=0.88)
        ax.set_title(f"Top {len(sub)} SVM Features — {cls_name.upper()}", fontweight="bold")
        ax.set_xlabel("LinearSVC Weight")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_keyword_audit(config_path: str = "configs/diagnostics_config.yaml") -> Tuple[pd.DataFrame, Dict]:
    """Run Linear SVM keyword extraction and KOL leakage audit using src/config.py paths."""
    cfg = load_config(config_path)
    paths = cfg["paths"]
    kw_cfg = cfg["error_and_keyword_analysis"]
    sc = kw_cfg.get("svm_best_scenario", "sc4")

    model_path = os.path.join(paths["models_svm_dir"], f"{sc}_svm_best.joblib")
    sc_dir = paths[f"{sc}_svm_dir"]

    train_df = read_split(sc_dir, "train")
    val_df = read_split(sc_dir, "validation")
    kol_col = detect_metadata_col(
        train_df,
        ["kol_name", "KOL_name", "kol", "KOL", "subject", "entity"],
        explicit=cfg.get("columns", {}).get("kol_col"),
    )
    kol_terms = _build_kol_token_set(
        [train_df, val_df],
        kol_col=kol_col,
        extra_aliases=kw_cfg.get("extra_kol_aliases", []),
    )

    kw_df, audit_report = extract_svm_top_keywords(
        model_path=model_path,
        top_k=int(kw_cfg.get("top_k_keywords", 25)),
        leakage_top_k=int(kw_cfg.get("leakage_check_top_k", 50)),
        kol_terms=kol_terms,
    )

    out_tables = paths["diagnostics_tables_dir"]
    out_figs = paths["diagnostics_figures_dir"]
    os.makedirs(out_tables, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)

    kw_csv = os.path.join(out_tables, f"svm_{sc}_top_keywords.csv")
    audit_json = os.path.join(out_tables, f"svm_{sc}_kol_leakage_audit.json")
    kw_fig = os.path.join(out_figs, f"svm_{sc}_top_keywords.png")

    kw_df.to_csv(kw_csv, index=False, encoding="utf-8-sig")
    with open(audit_json, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)
    plot_top_keywords(kw_df, kw_fig, top_n_plot=15)

    print(f"\n=== LINEAR SVM ({sc.upper()}) TOP KEYWORDS & KOL LEAKAGE AUDIT ===")
    print(f"Vocab size: {audit_report['vocab_size']} | KOL terms checked: {audit_report['n_kol_terms_checked']}")
    print(f"Leakage check (top {audit_report['leakage_check_top_k']}): {audit_report['status']} (hits={audit_report['n_leakage_hits']})")
    if audit_report["hits"]:
        print("Potential hits to inspect:", audit_report["hits"])
    for cls_name in ["negative", "neutral", "positive"]:
        top10 = kw_df[kw_df["class"] == cls_name].head(10)["feature"].tolist()
        print(f"  [{cls_name.upper():8s}] Top-10: {', '.join(top10)}")

    return kw_df, audit_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Linear SVM Keyword Extraction & KOL Leakage Audit")
    parser.add_argument("--config", type=str, default="configs/diagnostics_config.yaml")
    args = parser.parse_args()
    run_keyword_audit(args.config)
