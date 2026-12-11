"""
Reusable evaluation utilities for KOL_Crisis_Analysis (IE403).
Primary metric: Macro-F1 (per Phase 2 Technical Decision 2.1).
"""

import os
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


DEFAULT_LABEL_ORDER = ["negative", "neutral", "positive"]


def detect_columns(
    df: pd.DataFrame,
    id_col: Optional[str] = None,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    model: Optional[str] = None,
) -> Tuple[Optional[str], str, str]:
    """Auto-detect ID, text, and label columns if not explicitly provided."""
    cols = list(df.columns)
    for name, value in (("id", id_col), ("text", text_col), ("label", label_col)):
        if value is not None and value not in cols:
            raise ValueError(f"Configured {name} column {value!r} not found: {cols}")

    if id_col is None:
        for cand in ["sample_uid", "comment_id", "cmt_id", "id"]:
            if cand in cols:
                id_col = cand
                break

    if text_col is None:
        for cand in ([f"text_{model}"] if model else []) + [
            "text",
            "processed_text",
            "clean_text",

            "comment_text",
            "content",
        ] + (["text_svm", "text_phobert"] if model is None else []):
            if cand in cols:
                text_col = cand
                break
        if text_col is None:
            raise ValueError(
                f"Cannot auto-detect text column from {cols}. "
                "Please specify columns.text_col in configs/baseline_config.yaml."
            )

    if label_col is None:
        for cand in ["label", "final_label", "sentiment", "stance", "gold_label"]:
            if cand in cols:
                label_col = cand
                break
        if label_col is None:
            raise ValueError(
                f"Cannot auto-detect label column from {cols}. "
                "Please specify columns.label_col in configs/baseline_config.yaml."
            )

    if len({c for c in (id_col, text_col, label_col) if c is not None}) != (3 if id_col else 2):
        raise ValueError("ID, text and label columns must be distinct")
    return id_col, text_col, label_col


def normalize_labels(series: pd.Series) -> pd.Series:
    """Normalize string labels to lowercase stripped format."""
    if pd.Series(series).isna().any():
        raise ValueError("Missing labels")
    return pd.Series(series).astype(str).str.strip().str.lower()

def validate_labels(series, labels):
    values = normalize_labels(series)
    unknown = set(values) - set(labels)
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}; expected {labels}")
    return values

def load_train_validation(directory, columns, labels, model):
    """Read only train/validation, preserve ID strings and fail on leakage."""
    from pathlib import Path
    frames = []
    for split in ("train", "validation"):
        df = pd.read_csv(Path(directory) / f"{split}.csv", dtype=str, keep_default_na=False)
        if df.empty:
            raise ValueError(f"Empty {split} split")
        id_col, text_col, label_col = detect_columns(df, model=model, **columns)
        if not id_col:
            raise ValueError("A stable ID column is required for split checks")
        ids = df[id_col].str.strip()
        if ids.eq("").any() or ids.duplicated().any():
            raise ValueError(f"Missing or duplicate IDs in {split}")
        df[id_col] = ids
        df[label_col] = validate_labels(df[label_col], labels)
        if df[text_col].str.strip().eq("").any():
            raise ValueError(f"Blank text in {split}; repair upstream or document exclusion")
        if set(df[label_col]) != set(labels):
            raise ValueError(f"Missing class in {split}: {set(labels)-set(df[label_col])}")
        frames.append((df, id_col, text_col, label_col))
    a, b = frames
    if a[1:] != b[1:]:
        raise ValueError("Train/validation column mismatch")
    if set(a[0][a[1]]) & set(b[0][b[1]]):
        raise ValueError("Train/validation ID overlap")
    return a[0], b[0], *a[1:]

def verify_branch_alignment(a, b):
    """Compare ID/label pairs across SVM and PhoBERT (order independent)."""
    def pairs(bundle):
        return dict(zip(bundle[1][bundle[2]], bundle[1][bundle[4]])), dict(zip(bundle[0][bundle[2]], bundle[0][bundle[4]]))
    if pairs(a) != pairs(b):
        raise ValueError("SC1 SVM/PhoBERT split ID or label mismatch")


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    label_order: Optional[List[str]] = None,
) -> Dict:
    """Compute standard classification metrics with Macro-F1 as primary metric."""
    labels = label_order or DEFAULT_LABEL_ORDER
    if len(set(labels)) != len(labels) or not labels:
        raise ValueError("Invalid label order")
    y_true = validate_labels(y_true, labels)
    y_pred = validate_labels(y_pred, labels)
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Empty or unequal prediction lengths")
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    summary = {
        "model": model_name,
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "accuracy": float(acc),
    }
    for lbl in labels:
        summary[f"f1_{lbl}"] = round(float(report[lbl]["f1-score"]), 4)

    per_class_rows = []
    for lbl in labels:
        per_class_rows.append(
            {
                "model": model_name,
                "class": lbl,
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1_score": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
        )

    return {
        "summary": summary,
        "per_class": per_class_rows,
        "confusion_matrix": cm,
        "labels": labels,
    }


def plot_confusion_matrices(
    results_list: List[Dict],
    output_path: str,
) -> None:
    """Plot side-by-side confusion matrices for baseline models."""
    n = len(results_list)
    if not n:
        raise ValueError("No results to plot")
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, results_list):
        cm = res["confusion_matrix"]
        labels = res["labels"]
        title = f"{res['summary']['model']}\nMacro-F1: {res['summary']['macro_f1']:.4f}"
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            cbar=False,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_baseline_reports(
    results_list: List[Dict],
    tables_dir: str,
    figures_dir: str,
    prefix: str = "baseline",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Save summary CSV, per-class CSV, and confusion matrix figure."""
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    summary_df = pd.DataFrame([r["summary"] for r in results_list])
    per_class_rows = []
    for r in results_list:
        per_class_rows.extend(r["per_class"])
    per_class_df = pd.DataFrame(per_class_rows)

    summary_path = os.path.join(tables_dir, f"{prefix}_validation_summary.csv")
    per_class_path = os.path.join(tables_dir, f"{prefix}_per_class_metrics.csv")
    fig_path = os.path.join(figures_dir, f"{prefix}_confusion_matrices.png")

    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    per_class_df.to_csv(per_class_path, index=False, encoding="utf-8-sig")
    plot_confusion_matrices(results_list, fig_path)

    return summary_df, per_class_df


def verify_split_audit(audit_path: str) -> Dict:
    """Verify data/splits/v1/audit.json passed all integrity checks."""
    if not os.path.exists(audit_path):
        raise FileNotFoundError(f"Audit file not found: {audit_path}")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    if audit.get("checks") != "PASS":
        raise ValueError(f"Split audit did not PASS: {audit.get('checks')}")
    return audit
