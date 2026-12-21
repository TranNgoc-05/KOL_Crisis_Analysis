"""
Model Diagnostics & Robustness Evaluation Pipeline:
  1. Overfitting / Underfitting Audit & SVM Regularization Check
  2. LLM Label Ablation Study (gemini-3.8-flash Sample Weighting)
  3. Cross-Event Sentiment Sensitivity (Drama vs Positive, Counter-Event Recall/F1)
  4. Qualitative Error Analysis Sampling, SC1 vs SC4 Disagreements & SVM Keyword Audit
  5. Conditional Probability Prior / Threshold Tuning

Reuses:
  - src/config.py (load_config, columns_for)
  - src/evaluation/metrics.py (verify_split_audit, detect_columns, normalize_labels, evaluate_predictions)
  - src/models/phobert_utils.py (PhoBERTClassifier, compute_class_weights, set_all_seeds)
  - src/explanation/extract_keywords.py (run_keyword_audit, detect_metadata_col)

CLI usage (from project root):
    python -m src.evaluation.diagnostics --config configs/diagnostics_config.yaml --task overfitting
    python -m src.evaluation.diagnostics --config configs/diagnostics_config.yaml --task llm_ablation
    python -m src.evaluation.diagnostics --config configs/diagnostics_config.yaml --task llm_ablation --skip-phobert
    python -m src.evaluation.diagnostics --config configs/diagnostics_config.yaml --task cross_event
    python -m src.evaluation.diagnostics --config configs/diagnostics_config.yaml --task error_keywords
    python -m src.evaluation.diagnostics --config configs/diagnostics_config.yaml --task threshold
    python -m src.evaluation.diagnostics --config configs/diagnostics_config.yaml --task all
"""

import argparse
import gc
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.svm import LinearSVC

from src.evaluation.diagnostic_data import read_split, predictions
from src.config import columns_for, load_config
from src.evaluation.metrics import (
    detect_columns,
    evaluate_predictions,
    normalize_labels,
    verify_split_audit,
)
from src.explanation.extract_keywords import detect_metadata_col, run_keyword_audit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_split_pair(scenario_dir: str, col_cfg: Dict):
    train_df = read_split(scenario_dir, "train")
    val_df = read_split(scenario_dir, "validation")
    id_col, label_col = "sample_uid", "label"
    text_col = col_cfg.get("text_col") or ("text_svm" if "text_svm" in train_df else "text_phobert")
    return train_df, val_df, id_col, text_col, label_col


def _load_json_if_exists(path: Optional[str]) -> Dict:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _detect_llm_mask(train_df: pd.DataFrame, cfg: Dict) -> Tuple[np.ndarray, str]:
    """Return boolean mask where True = LLM-labeled row (e.g. gemini-3.8-flash)."""
    source_col = "label_source"
    sources = train_df[source_col]
    if not sources.isin(["human", "gemini-3.8-flash"]).all():
        raise ValueError("Unknown label source")
    is_llm = sources.eq("gemini-3.8-flash").to_numpy()
    print(sources.value_counts())
    return is_llm, source_col


# ---------------------------------------------------------------------------
# 1. Overfitting / Underfitting Diagnostics
# ---------------------------------------------------------------------------
def run_overfitting_audit(
    config_path: str = "configs/diagnostics_config.yaml",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Consolidate Train vs Validation Macro-F1 and Train-Val Gap across all SVM & PhoBERT models,
    flag severe overfitting, inspect multi-seed convergence, and run SVM C-regularization curves.
    """
    cfg = load_config(config_path)
    paths = cfg["paths"]
    audit_cfg = cfg["overfitting_audit"]
    gap_thr = float(audit_cfg.get("gap_warning_threshold", 0.15))
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])

    audit = verify_split_audit(paths["audit_file"])
    print(f"\n=== OVERFITTING / UNDERFITTING AUDIT (Split seed={audit['seed']}) ===")

    rows = []
    for family, summary_key in [("SVM", "svm_summary_file"), ("PhoBERT", "phobert_summary_file")]:
        sp = paths.get(summary_key)
        if sp and os.path.exists(sp):
            df = pd.read_csv(sp)
            for _, r in df.iterrows():
                tr_f1 = float(r["train_macro_f1"]) if "train_macro_f1" in df.columns and pd.notna(r["train_macro_f1"]) else np.nan
                va_f1 = float(r["macro_f1"])
                gap = round(tr_f1 - va_f1, 4) if pd.notna(tr_f1) else np.nan
                if pd.isna(gap):
                    diag = "UNKNOWN"
                elif gap > 0.35:
                    diag = "SEVERE_OVERFIT"
                elif gap > gap_thr:
                    diag = "MODERATE_OVERFIT"
                elif va_f1 < 0.40:
                    diag = "UNDERFIT"
                else:
                    diag = "BALANCED"

                rows.append(
                    {
                        "family": family,
                        "model": r["model"],
                        "train_macro_f1": round(tr_f1, 4) if pd.notna(tr_f1) else np.nan,
                        "val_macro_f1": round(va_f1, 4),
                        "train_val_gap": gap,
                        "val_accuracy": round(float(r["accuracy"]), 4),
                        "f1_negative": round(float(r["f1_negative"]), 4),
                        "f1_neutral": round(float(r["f1_neutral"]), 4),
                        "f1_positive": round(float(r["f1_positive"]), 4),
                        "best_epoch": r["best_epoch"] if "best_epoch" in df.columns else None,
                        "diagnosis": diag,
                    }
                )

    overfit_df = pd.DataFrame(rows)
    out_tables = paths["diagnostics_tables_dir"]
    out_figs = paths["diagnostics_figures_dir"]
    os.makedirs(out_tables, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)

    overfit_df.to_csv(os.path.join(out_tables, "overfitting_summary.csv"), index=False, encoding="utf-8-sig")
    print(overfit_df.to_string(index=False))

    if not overfit_df.empty and overfit_df["train_macro_f1"].notna().any():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
        x = np.arange(len(overfit_df))
        w = 0.36
        ax1.bar(x - w / 2, overfit_df["train_macro_f1"], w, label="Train Macro-F1", color="#95a5a6")
        ax1.bar(x + w / 2, overfit_df["val_macro_f1"], w, label="Val Macro-F1 (100% Human)", color="#1f4e79")
        ax1.set_xticks(x)
        ax1.set_xticklabels(overfit_df["model"], rotation=25, ha="right", fontsize=9)
        ax1.set_ylabel("Macro-F1")
        ax1.set_ylim(0, 1.08)
        ax1.set_title("Train vs Validation Macro-F1", fontweight="bold")
        ax1.legend()
        ax1.grid(axis="y", linestyle=":", alpha=0.5)

        bar_colors = [
            "#c0392b" if g > 0.35 else ("#e67e22" if g > gap_thr else "#27ae60")
            for g in overfit_df["train_val_gap"].fillna(0)
        ]
        bars = ax2.bar(x, overfit_df["train_val_gap"], color=bar_colors, alpha=0.9)
        ax2.axhline(gap_thr, color="#c0392b", linestyle="--", linewidth=1.3, label=f"Threshold ({gap_thr:.2f})")
        for b in bars:
            h = b.get_height()
            ax2.annotate(f"{h:.3f}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(overfit_df["model"], rotation=25, ha="right", fontsize=9)
        ax2.set_ylabel("Train - Val Macro-F1 Gap")
        ax2.set_title("Overfitting Gap by Model", fontweight="bold")
        ax2.legend()
        ax2.grid(axis="y", linestyle=":", alpha=0.5)

        plt.tight_layout()
        plt.savefig(os.path.join(out_figs, "train_vs_val_gap.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    # SVM C-Regularization Check
    svm_hp_all = _load_json_if_exists(paths.get("svm_best_hp_file"))
    col_cfg = columns_for(cfg, "svm")
    c_grid = [float(c) for c in audit_cfg.get("svm_c_grid", [0.01, 0.05, 0.1, 0.5, 1.0])]
    reg_rows = []

    for sc in audit_cfg.get("svm_check_scenarios", ["sc1", "sc4"]):
        sc_dir = paths[f"{sc}_svm_dir"]
        train_df, val_df, _, text_col, label_col = _load_split_pair(sc_dir, col_cfg)
        X_tr_text = train_df[text_col].fillna("").astype(str).tolist()
        y_tr = normalize_labels(train_df[label_col]).values
        X_va_text = val_df[text_col].fillna("").astype(str).tolist()
        y_va = normalize_labels(val_df[label_col]).values

        hp = svm_hp_all.get(sc, {}).get("best_params", svm_hp_all.get(sc, {}))
        if sc == "sc1":
            ngram_range = tuple(hp.get("ngram_range", (1, 3)))
            min_df = int(hp.get("min_df", 1))
            sublinear_tf = bool(hp.get("sublinear_tf", True))
            cw = hp.get("class_weight", "balanced")
        else:
            ngram_range = tuple(hp.get("ngram_range", (1, 1)))
            min_df = int(hp.get("min_df", 3))
            sublinear_tf = bool(hp.get("sublinear_tf", True))
            cw = hp.get("class_weight", "balanced")

        vec = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, sublinear_tf=sublinear_tf)
        X_tr = vec.fit_transform(X_tr_text)
        X_va = vec.transform(X_va_text)

        for c_val in c_grid:
            clf = LinearSVC(C=c_val, class_weight=cw, random_state=int(cfg.get("seed", 42)), max_iter=3000)
            clf.fit(X_tr, y_tr)
            tr_f1 = f1_score(y_tr, clf.predict(X_tr), labels=label_order, average="macro", zero_division=0)
            va_f1 = f1_score(y_va, clf.predict(X_va), labels=label_order, average="macro", zero_division=0)
            reg_rows.append(
                {
                    "scenario": sc.upper(),
                    "C": c_val,
                    "ngram_range": str(ngram_range),
                    "min_df": min_df,
                    "train_macro_f1": round(float(tr_f1), 4),
                    "val_macro_f1": round(float(va_f1), 4),
                    "train_val_gap": round(float(tr_f1 - va_f1), 4),
                }
            )

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(os.path.join(out_tables, "svm_regularization_check.csv"), index=False, encoding="utf-8-sig")

    if not reg_df.empty:
        scenarios_u = reg_df["scenario"].unique()
        fig, axes = plt.subplots(1, len(scenarios_u), figsize=(6.0 * len(scenarios_u), 4.2), squeeze=False)
        for idx, sc_u in enumerate(scenarios_u):
            ax = axes[0, idx]
            sub = reg_df[reg_df["scenario"] == sc_u]
            ax.plot(sub["C"], sub["train_macro_f1"], marker="o", label="Train Macro-F1", color="#95a5a6")
            ax.plot(sub["C"], sub["val_macro_f1"], marker="s", label="Val Macro-F1", color="#1f4e79", linewidth=2)
            ax.set_xscale("log")
            ax.set_xlabel("Regularization C (log scale)")
            ax.set_ylabel("Macro-F1")
            ax.set_title(f"SVM {sc_u} — Regularization Curve", fontweight="bold")
            ax.legend()
            ax.grid(linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(out_figs, "svm_regularization_curve.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    ms_path = paths.get("phobert_multiseed_runs_file")
    if ms_path and os.path.exists(ms_path):
        ms_df = pd.read_csv(ms_path)
        print("\n[AUDIT] PhoBERT Multi-Seed Convergence Check:")
        print(ms_df[["scenario", "seed", "best_epoch", "val_macro_f1", "f1_negative"]].to_string(index=False))

    for scenario in ("sc1", "sc3", "sc4"):
        history = os.path.join(paths["reports_tables_dir"], f"phobert_{scenario}_history.csv")
        if not os.path.isfile(history):
            print(f"Missing epoch history: {history} (epoch, train_loss, val_loss)")
            continue
        epochs = pd.read_csv(history).rename(columns={"eval_loss": "val_loss"})
        ax = epochs.sort_values("epoch").plot(x="epoch", y=["train_loss", "val_loss"],
                                              marker="o", title=f"PhoBERT {scenario.upper()}")
        ax.set_ylabel("Loss")
        ax.figure.savefig(os.path.join(out_figs, f"phobert_{scenario}_loss.png"), dpi=180)
        plt.close(ax.figure)
    return overfit_df, reg_df


# ---------------------------------------------------------------------------
# 2. LLM Label Ablation Study (gemini-3.8-flash Sample Weighting)
# ---------------------------------------------------------------------------
def _train_phobert_weighted_single(
    train_texts: List[str],
    y_train_ids: List[int],
    sample_weights: np.ndarray,
    val_texts: List[str],
    y_val_ids: List[int],
    label_order: List[str],
    model_name: str,
    pooling: str,
    max_seq_length: int,
    lr: float,
    batch_size: int,
    dropout: float,
    loss_type: str,
    epochs: int,
    patience: int,
    warmup_ratio: float,
    weight_decay: float,
    max_grad_norm: float,
    use_fp16: bool,
    num_workers: int,
    seed: int,
    checkpoint_dir: Optional[str] = None,
) -> Dict:
    """Fine-tune PhoBERT with per-sample weights (Human=1.0, LLM=w) and Early Stopping on Val Macro-F1."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from src.models.phobert_utils import PhoBERTClassifier, compute_class_weights, set_all_seeds

    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    id2label = {i: lbl for i, lbl in enumerate(label_order)}
    y_val_str = np.array([id2label[i] for i in y_val_ids])

    class WeightedPhoBERTDataset(Dataset):
        def __init__(self, texts, labels, weights):
            self.texts = [str(t) if pd.notna(t) else "" for t in texts]
            self.labels = labels
            self.weights = weights

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, idx):
            enc = tokenizer(
                self.texts[idx],
                truncation=True,
                padding="max_length",
                max_length=max_seq_length,
                return_tensors="pt",
            )
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(self.labels[idx], dtype=torch.long),
                "sample_weight": torch.tensor(float(self.weights[idx]), dtype=torch.float32),
            }

    train_ds = WeightedPhoBERTDataset(train_texts, y_train_ids, sample_weights)
    val_ds = WeightedPhoBERTDataset(val_texts, y_val_ids, np.ones(len(val_texts), dtype=np.float32))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    model = PhoBERTClassifier(model_name=model_name, num_labels=len(label_order), dropout=dropout, pooling=pooling).to(device)

    if loss_type == "weighted_ce":
        cw = compute_class_weights(y_train_ids, len(label_order)).to(device)
        criterion_none = nn.CrossEntropyLoss(weight=cw, reduction="none")
    else:
        criterion_none = nn.CrossEntropyLoss(reduction="none")

    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    opt_params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(opt_params, lr=lr)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * warmup_ratio), num_training_steps=total_steps)
    amp_enabled = bool(use_fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_f1 = -1.0
    best_ep = 0
    best_eval = None
    no_improve = 0

    for ep in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            sw = batch["sample_weight"].to(device)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                per_sample_loss = criterion_none(logits, labels)
                denominator = sw * cw[labels] if loss_type == "weighted_ce" else sw
                loss = (per_sample_loss * sw).sum() / denominator.sum().clamp_min(1e-6)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                val_preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
        y_pred_ids = np.concatenate(val_preds)
        y_pred_str = np.array([id2label[i] for i in y_pred_ids])
        ev = evaluate_predictions(y_val_str, y_pred_str, "PhoBERT_LLM_Ablation", label_order)
        val_f1 = ev["summary"]["macro_f1"]

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_ep = ep
            best_eval = ev
            if checkpoint_dir:
                os.makedirs(checkpoint_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, "model_state.pt"))
                tokenizer.save_pretrained(os.path.join(checkpoint_dir, "tokenizer"))
                with open(os.path.join(checkpoint_dir, "checkpoint_meta.json"), "w") as stream:
                    json.dump(dict(model_name=model_name, pooling=pooling, dropout=dropout,
                                   label_order=label_order, max_seq_length=max_seq_length,
                                   seed=seed, best_epoch=ep, macro_f1=float(val_f1)), stream)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"best_epoch": best_ep, "eval_res": best_eval}


def run_llm_label_ablation(
    config_path: str = "configs/diagnostics_config.yaml",
    skip_phobert: bool = False,
    dry_run: bool = False,
) -> pd.DataFrame:
    """
    LLM Label Ablation Study on best SVM (SC4) and best PhoBERT (SC1).
    Compares LLM sample weights [1.0, 0.7, 0.5, 0.0 (Human-only)] on the exact same
    100% Human Validation set.
    """
    cfg = load_config(config_path)
    paths = cfg["paths"]
    ab_cfg = cfg["llm_label_ablation"]
    seed = int(cfg.get("seed", 42))
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])
    label2id = {lbl: i for i, lbl in enumerate(label_order)}
    llm_weights = [float(w) for w in ab_cfg.get("llm_weights", [1.0, 0.7, 0.5, 0.0])]

    verify_split_audit(paths["audit_file"])
    import joblib
    from sklearn.pipeline import make_pipeline
    paths = dict(paths)
    if dry_run:
        for key in ("diagnostics_tables_dir", "diagnostics_figures_dir"):
            paths[key] = os.path.join(paths[key], "dry_run")
    model_dir = os.path.join(os.path.dirname(str(paths["models_svm_dir"])), "diagnostics")
    out_tables = paths["diagnostics_tables_dir"]
    out_figs = paths["diagnostics_figures_dir"]
    os.makedirs(out_tables, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)

    # --- Part A: SVM LLM Ablation ---
    svm_sc = ab_cfg.get("svm_scenario", "sc4")
    svm_hp_all = _load_json_if_exists(paths.get("svm_best_hp_file"))
    hp_svm = svm_hp_all.get(svm_sc, {}).get("best_params", svm_hp_all.get(svm_sc, {}))
    ngram_range = tuple(hp_svm.get("ngram_range", (1, 1)))
    min_df = int(hp_svm.get("min_df", 3))
    sublinear_tf = bool(hp_svm.get("sublinear_tf", True))
    c_val = float(hp_svm.get("C", 0.1))
    cw_svm = hp_svm.get("class_weight", "balanced")

    print(f"\n=== LLM LABEL ABLATION — LINEAR SVM ({svm_sc.upper()}) ===")
    tr_svm, va_svm, _, txt_col, lbl_col = _load_split_pair(paths[f"{svm_sc}_svm_dir"], columns_for(cfg, "svm"))
    is_llm_svm, _ = _detect_llm_mask(tr_svm, cfg)

    y_va_svm = normalize_labels(va_svm[lbl_col]).values
    X_va_texts = va_svm[txt_col].fillna("").astype(str).tolist()

    svm_rows = []
    for w_llm in llm_weights:
        strategy_name = "human_only_0.0" if w_llm <= 0.0 else f"llm_weight_{w_llm:.1f}"
        if w_llm <= 0.0:
            active_df = tr_svm.loc[~is_llm_svm].reset_index(drop=True)
            sw = np.ones(len(active_df), dtype=np.float64)
        else:
            active_df = tr_svm
            sw = np.where(is_llm_svm, w_llm, 1.0)

        X_tr_texts = active_df[txt_col].fillna("").astype(str).tolist()
        y_tr = normalize_labels(active_df[lbl_col]).values

        vec = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, sublinear_tf=sublinear_tf)
        X_tr_mat = vec.fit_transform(X_tr_texts)
        X_va_mat = vec.transform(X_va_texts)

        clf = LinearSVC(C=c_val, class_weight=cw_svm, random_state=seed, max_iter=3000)
        clf.fit(X_tr_mat, y_tr, sample_weight=sw)
        if not dry_run:
            os.makedirs(model_dir, exist_ok=True)
            joblib.dump(make_pipeline(vec, clf), os.path.join(model_dir, f"svm_{svm_sc}_{strategy_name}.joblib"))
        y_pred = clf.predict(X_va_mat)
        ev = evaluate_predictions(y_va_svm, y_pred, f"SVM_{svm_sc.upper()}_{strategy_name}", label_order)
        s = ev["summary"]

        svm_rows.append(
            {
                "family": f"SVM_{svm_sc.upper()}",
                "strategy": strategy_name,
                "llm_weight": w_llm,
                "train_rows": len(active_df),
                "val_macro_f1": s["macro_f1"],
                "val_accuracy": s["accuracy"],
                "f1_negative": s["f1_negative"],
                "f1_neutral": s["f1_neutral"],
                "f1_positive": s["f1_positive"],
            }
        )
        print(f"  [{strategy_name:14s}] n_train={len(active_df):4d} -> Val Macro-F1={s['macro_f1']:.4f} (Neg={s['f1_negative']:.4f}, Neu={s['f1_neutral']:.4f}, Pos={s['f1_positive']:.4f})")

    svm_ab_df = pd.DataFrame(svm_rows)
    svm_ab_df.to_csv(os.path.join(out_tables, "llm_ablation_svm.csv"), index=False, encoding="utf-8-sig")

    # --- Part B: PhoBERT LLM Ablation ---
    pb_rows = []
    if not skip_phobert:
        pb_sc = ab_cfg.get("phobert_scenario", "sc1")
        pb_hp_all = _load_json_if_exists(paths.get("phobert_best_hp_file"))
        pb_meta = pb_hp_all.get(pb_sc, {})
        bp = pb_meta.get("best_params", {})

        lr = float(bp.get("lr", 1e-5))
        bs = int(bp.get("batch_size", 16))
        dropout = float(bp.get("dropout", 0.2))
        loss_type = bp.get("loss_type", "weighted_ce")
        pooling = bp.get("pooling", "cls")
        max_seq_len = int(pb_meta.get("max_seq_length", 128))
        epochs = 1 if dry_run else int(ab_cfg.get("phobert_epochs", 5))

        print(f"\n=== LLM LABEL ABLATION — PHOBERT ({pb_sc.upper()}) ===")
        tr_pb, va_pb, _, txt_pb, lbl_pb = _load_split_pair(paths[f"{pb_sc}_phobert_dir"], columns_for(cfg, "phobert"))
        if dry_run:
            tr_pb = tr_pb.head(96).reset_index(drop=True)
            va_pb = va_pb.head(48).reset_index(drop=True)
        is_llm_pb, _ = _detect_llm_mask(tr_pb, cfg)

        va_texts = va_pb[txt_pb].fillna("").astype(str).tolist()
        y_va_ids = [label2id[x] for x in normalize_labels(va_pb[lbl_pb])]

        for w_llm in llm_weights:
            strategy_name = "human_only_0.0" if w_llm <= 0.0 else f"llm_weight_{w_llm:.1f}"
            if w_llm <= 0.0:
                active_df = tr_pb.loc[~is_llm_pb].reset_index(drop=True)
                sw = np.ones(len(active_df), dtype=np.float32)
            else:
                active_df = tr_pb
                sw = np.where(is_llm_pb, w_llm, 1.0).astype(np.float32)

            tr_texts = active_df[txt_pb].fillna("").astype(str).tolist()
            y_tr_ids = [label2id[x] for x in normalize_labels(active_df[lbl_pb])]

            t0 = time.time()
            out = _train_phobert_weighted_single(
                train_texts=tr_texts,
                y_train_ids=y_tr_ids,
                sample_weights=sw,
                val_texts=va_texts,
                y_val_ids=y_va_ids,
                label_order=label_order,
                model_name="vinai/phobert-base-v2",
                pooling=pooling,
                max_seq_length=max_seq_len,
                lr=lr,
                batch_size=bs,
                dropout=dropout,
                loss_type=loss_type,
                epochs=epochs,
                patience=int(ab_cfg.get("phobert_patience", 2)),
                warmup_ratio=float(ab_cfg.get("phobert_warmup_ratio", 0.1)),
                weight_decay=float(ab_cfg.get("phobert_weight_decay", 0.01)),
                max_grad_norm=float(ab_cfg.get("phobert_max_grad_norm", 1.0)),
                use_fp16=bool(ab_cfg.get("phobert_fp16", True)),
                num_workers=int(ab_cfg.get("phobert_num_workers", 2)),
                seed=seed,
                checkpoint_dir=None if dry_run else os.path.join(model_dir, f"phobert_{pb_sc}", strategy_name),
            )
            elapsed = time.time() - t0
            s = out["eval_res"]["summary"]
            pb_rows.append(
                {
                    "family": f"PhoBERT_{pb_sc.upper()}",
                    "strategy": strategy_name,
                    "llm_weight": w_llm,
                    "train_rows": len(active_df),
                    "best_epoch": out["best_epoch"],
                    "val_macro_f1": s["macro_f1"],
                    "val_accuracy": s["accuracy"],
                    "f1_negative": s["f1_negative"],
                    "f1_neutral": s["f1_neutral"],
                    "f1_positive": s["f1_positive"],
                    "elapsed_sec": round(elapsed, 1),
                }
            )
            print(f"  [{strategy_name:14s}] n_train={len(active_df):4d} -> Val Macro-F1={s['macro_f1']:.4f} (ep {out['best_epoch']}, {elapsed:.1f}s)")

        pb_ab_df = pd.DataFrame(pb_rows)
        pb_ab_df.to_csv(os.path.join(out_tables, "llm_ablation_phobert.csv"), index=False, encoding="utf-8-sig")
    else:
        print("\n[LLM ABLATION] Skipped PhoBERT retraining (--skip-phobert). Run on GPU/Colab to complete.")

    combined_df = pd.concat([svm_ab_df, pd.DataFrame(pb_rows)], ignore_index=True) if pb_rows else svm_ab_df.copy()
    suffix = "_svm_only" if skip_phobert else ""
    combined_df.to_csv(os.path.join(out_tables, f"llm_ablation_combined{suffix}.csv"), index=False, encoding="utf-8-sig")

    families = combined_df["family"].unique()
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    strategies = combined_df["strategy"].unique()
    x = np.arange(len(strategies))
    w = 0.35 if len(families) > 1 else 0.5
    colors = ["#7f8c8d", "#1f4e79"]

    for i, fam in enumerate(families):
        sub = combined_df[combined_df["family"] == fam].set_index("strategy").reindex(strategies)
        offset = (i - (len(families) - 1) / 2) * w
        bars = ax.bar(x + offset, sub["val_macro_f1"], w, label=fam, color=colors[i % len(colors)])
        for b in bars:
            h = b.get_height()
            if pd.notna(h):
                ax.annotate(f"{h:.4f}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(strategies, fontsize=10, fontweight="bold")
    ax.set_ylabel("Validation Macro-F1 (100% Human)")
    ax.set_title("LLM Label Ablation Study (gemini-3.8-flash Sample Weighting)", fontweight="bold")
    ax.set_ylim(0, min(1.0, float(combined_df["val_macro_f1"].max()) + 0.14))
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_figs, f"llm_ablation_comparison{suffix}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\n=== LLM WEIGHTING RECOMMENDATION (Based on 100% Human Validation) ===")
    for fam in families:
        sub = combined_df[combined_df["family"] == fam].sort_values("val_macro_f1", ascending=False)
        best = sub.iloc[0]
        print(f"  -> {fam}: Best strategy = {best['strategy']} (Val Macro-F1 = {best['val_macro_f1']:.4f})")

    return combined_df


# ---------------------------------------------------------------------------
# 3. Cross-Event Sentiment Sensitivity (Drama vs Positive)
# ---------------------------------------------------------------------------
def run_cross_event_sensitivity(
    config_path: str = "configs/diagnostics_config.yaml",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate Validation predictions split by event_type (Drama vs Positive),
    focusing specifically on counter-event comments:
      - Positive comments inside Drama events
      - Negative comments inside Positive events
    """
    cfg = load_config(config_path)
    paths = cfg["paths"]
    ce_cfg = cfg["cross_event_sensitivity"]
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])

    val_df = read_split(paths["sc1_svm_dir"], "validation")
    ev_col = "event_type"

    drama_kw = str(ce_cfg.get("drama_keyword", "drama")).lower()
    pos_kw = str(ce_cfg.get("positive_keyword", "positive")).lower()

    ev_series = val_df[ev_col].fillna("").astype(str).str.lower()
    is_drama = ev_series.str.contains(drama_kw, regex=False).values
    is_pos_ev = ev_series.str.contains(pos_kw, regex=False).values

    print(f"\n=== CROSS-EVENT SENTIMENT SENSITIVITY (col='{ev_col}') ===")
    print(f"Validation event split -> Drama rows: {int(is_drama.sum())} | Positive-event rows: {int(is_pos_ev.sum())}")

    pred_dir = paths["reports_predictions_dir"]
    overall_rows = []
    counter_rows = []

    for model_name, fname in ce_cfg.get("prediction_models", {}).items():
        fpath = os.path.join(pred_dir, fname)
        merged = predictions(fpath, val_df)
        merged[ev_col] = val_df[ev_col]

        m_ev = merged[ev_col].fillna("").astype(str).str.lower()
        m_drama = m_ev.str.contains(drama_kw, regex=False).values
        m_pos_ev = m_ev.str.contains(pos_kw, regex=False).values
        y_true = normalize_labels(merged["y_true"]).values
        y_pred = normalize_labels(merged["y_pred"]).values

        for grp_name, mask in [("Drama", m_drama), ("Positive_Event", m_pos_ev)]:
            if mask.sum() == 0:
                continue
            ev_res = evaluate_predictions(y_true[mask], y_pred[mask], f"{model_name}_{grp_name}", label_order)
            s = ev_res["summary"]
            overall_rows.append(
                {
                    "model": model_name,
                    "event_group": grp_name,
                    "n_samples": int(mask.sum()),
                    "macro_f1": s["macro_f1"],
                    "accuracy": s["accuracy"],
                    "f1_negative": s["f1_negative"],
                    "f1_neutral": s["f1_neutral"],
                    "f1_positive": s["f1_positive"],
                }
            )

        for slice_name, mask, target_cls in [
            ("Positive_in_Drama", m_drama, "positive"),
            ("Negative_in_Positive", m_pos_ev, "negative"),
        ]:
            yt = (y_true[mask] == target_cls).astype(int)
            yp = (y_pred[mask] == target_cls).astype(int)
            support = int(yt.sum())
            pred_cnt = int(yp.sum())
            tp = int(((yt == 1) & (yp == 1)).sum())
            rec = recall_score(yt, yp, zero_division=0)
            prec = precision_score(yt, yp, zero_division=0)
            f1 = f1_score(yt, yp, zero_division=0)
            counter_rows.append(
                {
                    "model": model_name,
                    "counter_slice": slice_name,
                    "support": support,
                    "predicted_count": pred_cnt,
                    "true_positives": tp,
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1": round(float(f1), 4),
                }
            )

    overall_df = pd.DataFrame(overall_rows)
    counter_df = pd.DataFrame(counter_rows)

    out_tables = paths["diagnostics_tables_dir"]
    out_figs = paths["diagnostics_figures_dir"]
    os.makedirs(out_tables, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)

    overall_df.to_csv(os.path.join(out_tables, "cross_event_overall.csv"), index=False, encoding="utf-8-sig")
    counter_df.to_csv(os.path.join(out_tables, "counter_event_sensitivity.csv"), index=False, encoding="utf-8-sig")

    print("\n--- Counter-Event Sentiment Sensitivity (Shortcut Learning Check) ---")
    print(counter_df.to_string(index=False))

    if not counter_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), squeeze=False)
        for idx, slice_name in enumerate(["Positive_in_Drama", "Negative_in_Positive"]):
            ax = axes[0, idx]
            sub = counter_df[counter_df["counter_slice"] == slice_name]
            y_pos = np.arange(len(sub))
            h = 0.36
            ax.barh(y_pos - h / 2, sub["recall"], h, label="Recall", color="#2980b9")
            ax.barh(y_pos + h / 2, sub["f1"], h, label="F1-score", color="#27ae60")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sub["model"], fontsize=8.5)
            ax.invert_yaxis()
            ax.set_xlim(0, 1.0)
            ax.set_xlabel("Score")
            support_val = int(sub["support"].iloc[0]) if len(sub) > 0 else 0
            ax.set_title(f"{slice_name.replace('_', ' ')} (n={support_val})", fontweight="bold")
            ax.legend()
            ax.grid(axis="x", linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(out_figs, "counter_event_recall_f1.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    return overall_df, counter_df


# ---------------------------------------------------------------------------
# 4. Qualitative Error Analysis Sampling + SVM Keyword Audit
# ---------------------------------------------------------------------------
def _auto_error_hint(text_sc1: str, text_sc4: str) -> str:
    """Provide a lightweight automated hint to speed up manual error coding."""
    t = str(text_sc1 or "").strip()
    words = t.split()
    hints = []
    if len(words) <= 4:
        hints.append("short_comment")
    if any(ch in t for ch in ["😂", "🤣", "🤡", "🙃", "👏", "❤️", "🙏", "🔥"]):
        hints.append("has_emoji")
    if t.lower() != str(text_sc4 or "").strip().lower():
        hints.append("text_changed_in_sc4")
    if "?" in t or "nhỉ" in t.lower() or "ghê" in t.lower() or "đỉnh" in t.lower():
        hints.append("check_sarcasm")
    return ";".join(hints) if hints else "inspect_context"


def run_error_and_keyword_analysis(
    config_path: str = "configs/diagnostics_config.yaml",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    A) Build aligned Validation error table comparing SVM (SC4) and PhoBERT (SC1 vs SC4),
       export a stratified sample of ~150 errors for manual qualitative coding,
       and export SC1-vs-SC4 disagreement table to explain why PhoBERT SC1 > SC3 > SC4.
    B) Run Linear SVM Top Keyword Extraction & KOL Leakage Audit.
    """
    cfg = load_config(config_path)
    paths = cfg["paths"]
    ea_cfg = cfg["error_and_keyword_analysis"]
    seed = int(cfg.get("seed", 42))

    val_sc1 = read_split(paths["sc1_phobert_dir"], "validation")
    def aligned_text(scenario):
        data = read_split(paths[f"{scenario}_phobert_dir"], "validation")
        return data.set_index("sample_uid").loc[val_sc1.sample_uid].reset_index()
    val_sc3 = aligned_text("sc3")
    val_sc4 = aligned_text("sc4")
    id_col, txt_col, lbl_col = "sample_uid", "text_phobert", "label"
    ev_col, kol_col = "event_type", "kol_name"

    base = pd.DataFrame(
        {
            "row_idx": np.arange(len(val_sc1)),
            "text_sc1": val_sc1[txt_col].fillna("").astype(str).values,
            "text_sc3": val_sc3[txt_col].fillna("").astype(str).values,
            "text_sc4": val_sc4[txt_col].fillna("").astype(str).values,
            "y_true": normalize_labels(val_sc1[lbl_col]).values,
        }
    )
    if id_col and id_col in val_sc1.columns:
        base.insert(0, id_col, val_sc1[id_col].values)
    if kol_col and kol_col in val_sc1.columns:
        base["kol_name"] = val_sc1[kol_col].values
    if ev_col and ev_col in val_sc1.columns:
        base["event_type"] = val_sc1[ev_col].values

    pred_dir = paths["reports_predictions_dir"]
    svm_sc = ea_cfg.get("svm_best_scenario", "sc4")
    pb_best = ea_cfg.get("phobert_best_scenario", "sc1")
    pb_cmp = ea_cfg.get("phobert_compare_scenario", "sc4")

    pred_files = {
        f"svm_{svm_sc}": os.path.join(pred_dir, f"svm_{svm_sc}_val_predictions.csv"),
        f"phobert_{pb_best}": os.path.join(pred_dir, f"phobert_{pb_best}_val_predictions.csv"),
        f"phobert_{pb_best}_ens": os.path.join(pred_dir, f"phobert_{pb_best}_ensemble_val_predictions.csv"),
        f"phobert_{pb_cmp}": os.path.join(pred_dir, f"phobert_{pb_cmp}_val_predictions.csv"),
    }

    for key, fpath in pred_files.items():
        if key.endswith("_ens") and not os.path.exists(fpath):
            continue
        pdf = predictions(fpath, val_sc1)
        base[f"{key}_pred"] = normalize_labels(pdf["y_pred"]).values
        if "confidence" in pdf.columns:
            base[f"{key}_conf"] = pdf["confidence"].values
        elif "decision_margin" in pdf.columns:
            base[f"{key}_margin"] = pdf["decision_margin"].values

    svm_col = f"svm_{svm_sc}_pred"
    pb_col = f"phobert_{pb_best}_pred"
    pb_cmp_col = f"phobert_{pb_cmp}_pred"

    def _err_group(r):
        s_ok = r[svm_col] == r["y_true"]
        p_ok = r[pb_col] == r["y_true"]
        if not s_ok and not p_ok:
            return "both_wrong"
        if not p_ok and s_ok:
            return "phobert_wrong_svm_right"
        if p_ok and not s_ok:
            return "svm_wrong_phobert_right"
        return "both_right"

    base["error_group"] = base.apply(_err_group, axis=1)
    base["auto_hint"] = [
        _auto_error_hint(t1, t4) for t1, t4 in zip(base["text_sc1"], base["text_sc4"])
    ]

    err_only = base[base["error_group"] != "both_right"].copy()
    sample_n = min(int(ea_cfg.get("error_sample_size", 150)), len(err_only))

    rng = np.random.RandomState(seed)
    sampled_parts = []
    for _, gdf in err_only.groupby("error_group"):
        k = max(1, int(round(sample_n * len(gdf) / max(len(err_only), 1))))
        k = min(k, len(gdf))
        sampled_parts.append(gdf.sample(n=k, random_state=rng))
    sample_df = pd.concat(sampled_parts, ignore_index=True).head(sample_n) if sampled_parts else err_only.copy()
    sample_df["manual_error_category"] = ""
    sample_df["manual_notes"] = ""

    disagree_df = pd.DataFrame()
    if pb_col in base.columns and pb_cmp_col in base.columns:
        sc1_ok = base[pb_col] == base["y_true"]
        sc4_ok = base[pb_cmp_col] == base["y_true"]
        disagree_df = base[sc1_ok != sc4_ok].copy()
        disagree_df["winner"] = np.where(sc1_ok[sc1_ok != sc4_ok], f"PhoBERT_{pb_best.upper()}", f"PhoBERT_{pb_cmp.upper()}")

    out_err = paths["error_analysis_dir"]
    os.makedirs(out_err, exist_ok=True)
    sample_path = os.path.join(out_err, "val_error_sample_for_manual_coding.csv")
    all_err_path = os.path.join(out_err, "val_all_model_predictions_aligned.csv")
    disagree_path = os.path.join(out_err, f"phobert_{pb_best}_vs_{pb_cmp}_disagreements.csv")

    if os.path.exists(sample_path):
        sample_path = sample_path.replace(".csv", "_regenerated.csv")
    sample_df.to_csv(sample_path, index=False, encoding="utf-8-sig")
    base.to_csv(all_err_path, index=False, encoding="utf-8-sig")
    disagree_df.to_csv(disagree_path, index=False, encoding="utf-8-sig")

    print("\n=== QUALITATIVE ERROR ANALYSIS SAMPLING ===")
    print("Error group breakdown on Validation:")
    print(base["error_group"].value_counts().to_string())
    print(f"Exported {len(sample_df)} sampled errors for manual coding -> {sample_path}")
    if not disagree_df.empty:
        print("PhoBERT SC1 vs SC4 disagreement winners:")
        print(disagree_df["winner"].value_counts().to_string())

    kw_df, leakage_audit = run_keyword_audit(config_path)
    return sample_df, disagree_df, kw_df, leakage_audit


# ---------------------------------------------------------------------------
# 5. Conditional Probability Prior / Threshold Adjustment
# ---------------------------------------------------------------------------
def run_threshold_tuning(
    config_path: str = "configs/diagnostics_config.yaml",
) -> Dict:
    """
    Check if Neutral over-prediction hurts Negative/Positive Recall on Validation,
    and evaluate class probability multipliers [w_neg, 1.0, w_pos].
    """
    cfg = load_config(config_path)
    paths = cfg["paths"]
    th_cfg = cfg.get("threshold_tuning", {})
    if not th_cfg.get("enabled", False):
        return {"status": "disabled"}
    validation = read_split(paths["sc1_phobert_dir"], "validation")
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])
    pred_dir = paths["reports_predictions_dir"]

    w_min = float(th_cfg.get("multiplier_min", 0.70))
    w_max = float(th_cfg.get("multiplier_max", 1.50))
    w_step = float(th_cfg.get("multiplier_step", 0.05))
    grid = np.round(np.arange(w_min, w_max + 1e-9, w_step), 3)

    results = {}
    print("\n=== CONDITIONAL PROBABILITY THRESHOLD / PRIOR TUNING ===")

    for model_name, fname in th_cfg.get("target_prediction_files", {}).items():
        fpath = os.path.join(pred_dir, fname)
        df = predictions(fpath, validation)
        prob_cols = [f"prob_{lbl}" for lbl in label_order]
        if not all(c in df.columns for c in prob_cols):
            raise ValueError(f"{fpath}: missing {prob_cols}")

        y_true = normalize_labels(df["y_true"]).values
        probs = df[prob_cols].to_numpy(dtype=float)
        if not np.allclose(probs.sum(axis=1), 1, atol=0.001) or (probs < 0).any():
            raise ValueError(f"{fpath}: invalid probabilities")

        base_pred = np.array([label_order[i] for i in np.argmax(probs, axis=1)])
        base_ev = evaluate_predictions(y_true, base_pred, model_name, label_order)["summary"]

        true_neu_pct = float(np.mean(y_true == "neutral") * 100)
        pred_neu_pct = float(np.mean(base_pred == "neutral") * 100)
        if pred_neu_pct <= true_neu_pct:
            results[model_name] = {"status": "no_neutral_excess"}
            continue
        best_f1 = base_ev["macro_f1"]
        best_mult = [1.0, 1.0, 1.0]
        best_ev = base_ev

        for w_neg in grid:
            for w_pos in grid:
                mult = np.array([w_neg, 1.0, w_pos], dtype=np.float64)
                adj_pred = np.array([label_order[i] for i in np.argmax(probs * mult, axis=1)])
                f1 = f1_score(y_true, adj_pred, labels=label_order, average="macro", zero_division=0)
                if f1 > best_f1:
                    best_f1 = float(f1)
                    best_mult = [float(w_neg), 1.0, float(w_pos)]
                    best_ev = evaluate_predictions(y_true, adj_pred, f"{model_name}_Tuned", label_order)["summary"]

        delta = round(best_f1 - base_ev["macro_f1"], 4)
        results[model_name] = {
            "true_neutral_pct": round(true_neu_pct, 2),
            "pred_neutral_pct_before": round(pred_neu_pct, 2),
            "baseline_macro_f1": base_ev["macro_f1"],
            "tuned_macro_f1": round(best_f1, 4),
            "delta_macro_f1": delta,
            "best_multipliers": {"negative": best_mult[0], "neutral": best_mult[1], "positive": best_mult[2]},
            "tuned_f1_per_class": {
                "negative": best_ev["f1_negative"],
                "neutral": best_ev["f1_neutral"],
                "positive": best_ev["f1_positive"],
            },
            "recommendation": "APPLY_IF_NEEDED" if delta >= 0.005 else "KEEP_DEFAULT_ARGMAX",
        }
        print(
            f"  [{model_name}] Neutral true={true_neu_pct:.1f}% vs pred={pred_neu_pct:.1f}% | "
            f"Macro-F1: {base_ev['macro_f1']:.4f} -> {best_f1:.4f} (delta={delta:+.4f}) | "
            f"mult={best_mult} -> {results[model_name]['recommendation']}"
        )

    out_tables = paths["diagnostics_tables_dir"]
    os.makedirs(out_tables, exist_ok=True)
    out_json = os.path.join(out_tables, "threshold_tuning_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Diagnostics & Robustness Evaluation Pipeline")
    parser.add_argument("--config", type=str, default="configs/diagnostics_config.yaml")
    parser.add_argument(
        "--task",
        type=str,
        choices=["overfitting", "llm_ablation", "cross_event", "error_keywords", "threshold", "all"],
        default="all",
        help="Diagnostic task to execute",
    )
    parser.add_argument(
        "--skip-phobert",
        action="store_true",
        help="Skip PhoBERT retraining in llm_ablation (useful when running on CPU)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Quick sanity check for PhoBERT in llm_ablation (96 train / 48 val rows, 1 epoch)",
    )
    args = parser.parse_args()

    if args.task in ("overfitting", "all"):
        run_overfitting_audit(args.config)
    if args.task in ("llm_ablation", "all"):
        run_llm_label_ablation(args.config, skip_phobert=args.skip_phobert, dry_run=args.dry_run)
    if args.task in ("cross_event", "all"):
        run_cross_event_sensitivity(args.config)
    if args.task in ("error_keywords", "all"):
        run_error_and_keyword_analysis(args.config)
    if args.task in ("threshold", "all"):
        run_threshold_tuning(args.config)
