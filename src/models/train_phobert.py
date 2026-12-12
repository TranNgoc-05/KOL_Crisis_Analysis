"""
Phase 4: PhoBERT-base-v2 Fine-tuning, Hyperparameter Search & Multi-seed Runs (SC1, SC3, SC4).
Uses shared path/config utilities from src/config.py and metrics from src/evaluation/metrics.py.

CLI usage (from project root):
    python -m src.models.train_phobert --config configs/phobert_config.yaml --step audit
    python -m src.models.train_phobert --config configs/phobert_config.yaml --step tune
    python -m src.models.train_phobert --config configs/phobert_config.yaml --step multiseed
    python -m src.models.train_phobert --config configs/phobert_config.yaml --step all
"""

import argparse
import copy
import gc
import itertools
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from src.config import columns_for, load_config
from src.evaluation.metrics import (
    evaluate_predictions,
    normalize_labels,
    save_baseline_reports,
    verify_split_audit,
)
from src.models.phobert_utils import (
    PhoBERTClassifier,
    PhoBERTDataset,
    audit_token_lengths,
    compute_class_weights,
    load_phobert_splits,
    plot_learning_curves,
    plot_phobert_vs_svm,
    set_all_seeds,
)


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run evaluation on a DataLoader and return (avg_loss, probs [N, C], y_true_ids [N])."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs = []
    all_labels = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    return avg_loss, np.vstack(all_probs), np.concatenate(all_labels)


def train_single_run(
    train_texts: List[str],
    y_train_ids: List[int],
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
    scheduler_type: str,
    weight_decay: float,
    max_grad_norm: float,
    use_fp16: bool,
    num_workers: int,
    seed: int,
    device: torch.device,
    tokenizer=None,
) -> Dict:
    """
    Train one PhoBERT configuration with AdamW, Linear/Cosine Warmup,
    Gradient Clipping (1.0), and Early Stopping on Validation Macro-F1.
    """
    set_all_seeds(seed)
    id2label = {i: lbl for i, lbl in enumerate(label_order)}
    y_val_str = np.array([id2label[i] for i in y_val_ids])

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_ds = PhoBERTDataset(train_texts, y_train_ids, tokenizer, max_length=max_seq_length)
    val_ds = PhoBERTDataset(val_texts, y_val_ids, tokenizer, max_length=max_seq_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = PhoBERTClassifier(
        model_name=model_name,
        num_labels=len(label_order),
        dropout=dropout,
        pooling=pooling,
    ).to(device)

    if loss_type == "weighted_ce":
        cw = compute_class_weights(y_train_ids, len(label_order)).to(device)
        criterion = nn.CrossEntropyLoss(weight=cw)
    else:
        criterion = nn.CrossEntropyLoss()

    # Standard AdamW parameter grouping (no weight decay on bias / LayerNorm)
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    optimizer_grouped_params = [
        {
            "params": [
                p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_params, lr=lr)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    if scheduler_type == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

    amp_enabled = bool(use_fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    best_val_probs = None
    best_eval_res = None
    no_improve = 0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        train_loss = running_loss / max(n_seen, 1)
        val_loss, val_probs, _ = predict_loader(model, val_loader, criterion, device)
        val_pred_ids = np.argmax(val_probs, axis=-1)
        val_pred_str = np.array([id2label[i] for i in val_pred_ids])
        val_res = evaluate_predictions(y_val_str, val_pred_str, "PhoBERT", label_order)
        val_macro_f1 = val_res["summary"]["macro_f1"]

        history.append(
            {
                "epoch": ep,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_f1": val_macro_f1,
                "val_accuracy": val_res["summary"]["accuracy"],
            }
        )

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            best_val_probs = val_probs
            best_eval_res = val_res
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Restore best weights & compute Train Macro-F1 for overfitting visibility (Phase 5 prep)
    model.load_state_dict(best_state)
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    _, train_probs, _ = predict_loader(model, train_eval_loader, criterion, device)
    train_pred_ids = np.argmax(train_probs, axis=-1)
    y_train_str = np.array([id2label[i] for i in y_train_ids])
    train_pred_str = np.array([id2label[i] for i in train_pred_ids])
    train_res = evaluate_predictions(y_train_str, train_pred_str, "PhoBERT_Train", label_order)
    train_macro_f1 = train_res["summary"]["macro_f1"]

    return {
        "model": model,
        "tokenizer": tokenizer,
        "best_epoch": best_epoch,
        "val_macro_f1": best_val_f1,
        "train_macro_f1": train_macro_f1,
        "eval_res": best_eval_res,
        "val_probs": best_val_probs,
        "history": history,
    }


def _save_val_predictions(
    val_df: pd.DataFrame,
    id_col: Optional[str],
    y_val_str: np.ndarray,
    val_probs: np.ndarray,
    label_order: List[str],
    out_path: str,
) -> pd.DataFrame:
    """Save Validation predictions and softmax probability distribution for Phase 5."""
    pred_ids = np.argmax(val_probs, axis=-1)
    y_pred_str = np.array([label_order[i] for i in pred_ids])
    sorted_probs = np.sort(val_probs, axis=1)

    pred_dict = {
        "y_true": y_val_str,
        "y_pred": y_pred_str,
        "confidence": np.round(sorted_probs[:, -1], 6),
        "prob_margin": np.round(sorted_probs[:, -1] - sorted_probs[:, -2], 6),
    }
    for i, lbl in enumerate(label_order):
        pred_dict[f"prob_{lbl}"] = np.round(val_probs[:, i], 6)

    pred_df = pd.DataFrame(pred_dict)
    if id_col and id_col in val_df.columns:
        pred_df.insert(0, id_col, val_df[id_col].values)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pred_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return pred_df


def _resolve_max_seq_length(cfg: Dict) -> int:
    explicit = cfg["model"].get("max_seq_length")
    if explicit is not None:
        return int(explicit)
    audit_csv = os.path.join(
        cfg["paths"]["reports_tables_dir"], "phobert_token_length_audit.csv"
    )
    if os.path.exists(audit_csv):
        df = pd.read_csv(audit_csv)
        max_p99 = float(df.loc[df["split"] == "train", "p99_len"].max())
        return 128 if max_p99 <= 128 else 256
    _, rec = audit_token_lengths(cfg)
    return rec


def run_phobert_tuning(
    config_path: str = "configs/phobert_config.yaml",
    target_scenarios: Optional[List[str]] = None,
    dry_run: bool = False,
):
    """
    Steps 4.2, 4.3, 4.4: Fine-tune PhoBERT-base-v2 on SC1, SC3, SC4 with
    configured tuning strategy ('budget' or 'full'), save best checkpoints,
    learning curves, softmax predictions, and verify Phase 4 exit criteria.
    """
    cfg = load_config(config_path)
    paths = cfg["paths"]
    seed = int(cfg.get("seed", 42))
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])
    label2id = {lbl: i for i, lbl in enumerate(label_order)}
    col_cfg = columns_for(cfg, "phobert")

    audit = verify_split_audit(paths["audit_file"])
    device = _get_device()
    print(f"[AUDIT PASS] Seed={audit['seed']} | Device={device}")

    max_seq_len = _resolve_max_seq_length(cfg)
    model_name = cfg["model"]["name"]
    pooling = cfg["model"].get("pooling", "cls")
    tr_cfg = cfg["training"]
    tu_cfg = cfg["tuning"]

    epochs = 1 if dry_run else int(tr_cfg.get("epochs", 5))
    patience = int(tr_cfg.get("patience", 2))
    warmup_ratio = float(tr_cfg.get("warmup_ratio", 0.1))
    scheduler_type = tr_cfg.get("scheduler", "linear")
    weight_decay = float(tr_cfg.get("weight_decay", 0.01))
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))
    use_fp16 = bool(tr_cfg.get("fp16", True))
    num_workers = int(tr_cfg.get("num_workers", 2))

    strategy = tu_cfg.get("strategy", "budget").lower()
    anchor_sc = tu_cfg.get("anchor_scenario", "sc4")
    top_k_transfer = int(tu_cfg.get("top_k_transfer", 2))

    all_scenarios = target_scenarios or list(cfg["scenarios"].keys())
    # In budget mode, always tune anchor_scenario first so we can transfer top-K configs
    if strategy == "budget" and anchor_sc in all_scenarios:
        ordered_scenarios = [anchor_sc] + [s for s in all_scenarios if s != anchor_sc]
    else:
        ordered_scenarios = all_scenarios

    full_grid = list(
        itertools.product(
            [float(x) for x in tu_cfg["learning_rates"]],
            [int(x) for x in tu_cfg["batch_sizes"]],
            [float(x) for x in tu_cfg["dropouts"]],
            list(tu_cfg["loss_types"]),
        )
    )
    if dry_run:
        full_grid = full_grid[:1]

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    tuning_logs = []
    best_meta_map = {}
    history_map = {}
    summary_results = []
    transferred_grid = None

    for sc_key in ordered_scenarios:
        sc_dir = paths[cfg["scenarios"][sc_key]]
        train_df, val_df, id_col, text_col, label_col = load_phobert_splits(sc_dir, col_cfg)
        if dry_run:
            train_df = train_df.head(64)
            val_df = val_df.head(32)

        train_texts = train_df[text_col].fillna("").astype(str).tolist()
        y_train_ids = [label2id[x] for x in normalize_labels(train_df[label_col])]
        val_texts = val_df[text_col].fillna("").astype(str).tolist()
        y_val_str = normalize_labels(val_df[label_col]).values
        y_val_ids = [label2id[x] for x in y_val_str]

        if strategy == "budget" and sc_key != anchor_sc and transferred_grid is not None:
            sc_grid = transferred_grid
        else:
            sc_grid = full_grid

        print(
            f"\n=== TUNING PHOBERT [{sc_key.upper()}] | max_len={max_seq_len} "
            f"| configs={len(sc_grid)} | strategy={strategy} ==="
        )

        best_score = -1.0
        best_run = None
        best_cfg_tuple = None
        sc_logs = []

        for idx, (lr, bs, dropout, loss_type) in enumerate(sc_grid, start=1):
            t0 = time.time()
            run_out = train_single_run(
                train_texts=train_texts,
                y_train_ids=y_train_ids,
                val_texts=val_texts,
                y_val_ids=y_val_ids,
                label_order=label_order,
                model_name=model_name,
                pooling=pooling,
                max_seq_length=max_seq_len,
                lr=lr,
                batch_size=bs,
                dropout=dropout,
                loss_type=loss_type,
                epochs=epochs,
                patience=patience,
                warmup_ratio=warmup_ratio,
                scheduler_type=scheduler_type,
                weight_decay=weight_decay,
                max_grad_norm=max_grad_norm,
                use_fp16=use_fp16,
                num_workers=num_workers,
                seed=seed,
                device=device,
                tokenizer=tokenizer,
            )
            elapsed = time.time() - t0
            s = run_out["eval_res"]["summary"]
            log_row = {
                "scenario": sc_key,
                "lr": lr,
                "batch_size": bs,
                "dropout": dropout,
                "loss_type": loss_type,
                "max_seq_length": max_seq_len,
                "best_epoch": run_out["best_epoch"],
                "val_macro_f1": run_out["val_macro_f1"],
                "train_macro_f1": run_out["train_macro_f1"],
                "train_val_gap": round(run_out["train_macro_f1"] - run_out["val_macro_f1"], 4),
                "val_weighted_f1": s["weighted_f1"],
                "val_accuracy": s["accuracy"],
                "f1_negative": s["f1_negative"],
                "f1_neutral": s["f1_neutral"],
                "f1_positive": s["f1_positive"],
                "elapsed_sec": round(elapsed, 1),
            }
            sc_logs.append(log_row)
            tuning_logs.append(log_row)

            print(
                f"  [{idx}/{len(sc_grid)}] lr={lr:.0e}, bs={bs}, drop={dropout}, "
                f"loss={loss_type} -> Val Macro-F1={run_out['val_macro_f1']:.4f} "
                f"(ep {run_out['best_epoch']}, {elapsed:.1f}s)"
            )

            if run_out["val_macro_f1"] > best_score:
                if best_run is not None:
                    del best_run["model"]
                best_score = run_out["val_macro_f1"]
                best_run = run_out
                best_cfg_tuple = (lr, bs, dropout, loss_type)
            else:
                del run_out["model"]

            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Prepare top-K transfer list after finishing anchor scenario in budget mode
        if strategy == "budget" and sc_key == anchor_sc:
            ranked = sorted(sc_logs, key=lambda r: r["val_macro_f1"], reverse=True)
            transferred_grid = [
                (r["lr"], r["batch_size"], r["dropout"], r["loss_type"])
                for r in ranked[:top_k_transfer]
            ]
            print(f"[BUDGET TRANSFER] Top-{len(transferred_grid)} configs from {anchor_sc.upper()}: {transferred_grid}")

        # Save best checkpoint, predictions, and summary for this scenario
        lr_b, bs_b, drop_b, loss_b = best_cfg_tuple
        ckpt_dir = os.path.join(paths["models_dir"], sc_key, "best_single_seed")
        best_run["model"].save_checkpoint(
            ckpt_dir,
            tokenizer=tokenizer,
            extra_meta={
                "scenario": sc_key,
                "seed": seed,
                "max_seq_length": max_seq_len,
                "lr": lr_b,
                "batch_size": bs_b,
                "dropout": drop_b,
                "loss_type": loss_b,
                "best_epoch": best_run["best_epoch"],
                "val_macro_f1": best_run["val_macro_f1"],
                "label_order": label_order,
            },
        )
        del best_run["model"]
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        pred_path = os.path.join(
            paths["reports_predictions_dir"], f"phobert_{sc_key}_val_predictions.csv"
        )
        _save_val_predictions(
            val_df, id_col, y_val_str, best_run["val_probs"], label_order, pred_path
        )

        # Format evaluation result for report tables
        eval_res = best_run["eval_res"]
        eval_res["summary"]["model"] = f"Tuned_PhoBERT_{sc_key.upper()}"
        eval_res["summary"]["train_macro_f1"] = best_run["train_macro_f1"]
        eval_res["summary"]["train_val_gap"] = round(
            best_run["train_macro_f1"] - eval_res["summary"]["macro_f1"], 4
        )
        eval_res["summary"]["best_epoch"] = best_run["best_epoch"]
        eval_res["summary"]["best_params"] = (
            f"lr={lr_b:.0e}, bs={bs_b}, drop={drop_b}, loss={loss_b}, max_len={max_seq_len}"
        )
        for pc in eval_res["per_class"]:
            pc["model"] = f"Tuned_PhoBERT_{sc_key.upper()}"

        summary_results.append(eval_res)
        history_map[sc_key] = best_run["history"]
        best_meta_map[sc_key] = {
            "scenario": sc_key,
            "checkpoint_dir": ckpt_dir,
            "predictions_path": pred_path,
            "max_seq_length": max_seq_len,
            "best_params": {
                "lr": lr_b,
                "batch_size": bs_b,
                "dropout": drop_b,
                "loss_type": loss_b,
                "pooling": pooling,
            },
            "best_epoch": best_run["best_epoch"],
            "val_macro_f1": best_run["val_macro_f1"],
            "train_macro_f1": best_run["train_macro_f1"],
            "history": best_run["history"],
        }

    # Sort summary results in canonical scenario order (sc1, sc3, sc4)
    sc_rank = {k: i for i, k in enumerate(cfg["scenarios"].keys())}
    summary_results.sort(key=lambda r: sc_rank.get(r["summary"]["model"].split("_")[-1].lower(), 99))

    tables_dir = paths["reports_tables_dir"]
    figures_dir = paths["reports_figures_dir"]
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    logs_df = pd.DataFrame(tuning_logs).sort_values(
        by=["scenario", "val_macro_f1"], ascending=[True, False]
    )
    logs_df.to_csv(
        os.path.join(tables_dir, "phobert_tuning_logs.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    with open(
        os.path.join(tables_dir, "phobert_best_hyperparams.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(best_meta_map, f, indent=2, ensure_ascii=False)

    summary_df, per_class_df = save_baseline_reports(
        summary_results,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        prefix="phobert_tuned",
    )

    # Plots: learning curves & PhoBERT vs SVM comparison
    ordered_hist = {k: history_map[k] for k in cfg["scenarios"].keys() if k in history_map}
    plot_learning_curves(
        ordered_hist, os.path.join(figures_dir, "phobert_learning_curves.png")
    )
    plot_phobert_vs_svm(
        summary_df,
        paths.get("svm_summary_file"),
        os.path.join(figures_dir, "phobert_vs_svm_comparison.png"),
    )

    print("\n=== PHASE 4 TUNED PHOBERT VALIDATION SUMMARY ===")
    print(summary_df.to_string(index=False))

    # Exit Criteria Check vs Phase 3 SVM
    _print_exit_criteria(summary_df, paths.get("svm_summary_file"), best_meta_map)
    return summary_df, per_class_df, logs_df, best_meta_map


def _print_exit_criteria(
    pb_summary_df: pd.DataFrame,
    svm_summary_file: Optional[str],
    best_meta_map: Dict,
) -> None:
    print("\n=== PHASE 4 EXIT CRITERIA CHECK ===")
    all_saved = all(
        os.path.exists(os.path.join(m["checkpoint_dir"], "model_state.pt"))
        for m in best_meta_map.values()
    )
    print(f"1. All scenario checkpoints saved: {'PASS' if all_saved else 'FAIL'}")

    beats_all = True
    if svm_summary_file and os.path.exists(svm_summary_file):
        svm_df = pd.read_csv(svm_summary_file)
        for _, row in pb_summary_df.iterrows():
            sc = str(row["model"]).split("_")[-1].upper()
            pb_f1 = float(row["macro_f1"])
            svm_match = svm_df.loc[svm_df["model"].str.upper().str.endswith(f"_{sc}"), "macro_f1"]
            if len(svm_match) > 0:
                svm_f1 = float(svm_match.values[0])
                ok = pb_f1 > svm_f1
                beats_all = beats_all and ok
                print(
                    f"2. [{sc}] PhoBERT ({pb_f1:.4f}) > Tuned SVM ({svm_f1:.4f}): "
                    f"{'PASS' if ok else 'WARN'} (delta={pb_f1 - svm_f1:+.4f})"
                )
    else:
        print("2. svm_tuned_validation_summary.csv not found for auto-comparison.")

    if all_saved and beats_all:
        print("\n[EXIT CRITERIA PASS] Ready for Step 4.5 (Multi-seed) or Phase 5 (Diagnostics)!")
    else:
        print("\n[EXIT CRITERIA WARNING] Inspect learning curves & hyperparameters before Phase 5.")


def run_phobert_multiseed(
    config_path: str = "configs/phobert_config.yaml",
    target_scenarios: Optional[List[str]] = None,
    dry_run: bool = False,
):
    """
    Step 4.5: Run best hyperparameters per scenario across multiple seeds (e.g. 42, 100, 2026).
    Saves each seed checkpoint, computes Mean +/- Std Macro-F1, and evaluates
    Soft Voting Ensemble on Validation.
    """
    cfg = load_config(config_path)
    paths = cfg["paths"]
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])
    label2id = {lbl: i for i, lbl in enumerate(label_order)}
    col_cfg = columns_for(cfg, "phobert")
    tr_cfg = cfg["training"]
    ms_cfg = cfg.get("multiseed", {})

    seeds = [42, 100] if dry_run else [int(s) for s in ms_cfg.get("seeds", [42, 100, 2026])]
    epochs = 1 if dry_run else int(tr_cfg.get("epochs", 5))
    device = _get_device()

    best_hp_path = os.path.join(
        paths["reports_tables_dir"], "phobert_best_hyperparams.json"
    )
    if not os.path.exists(best_hp_path):
        raise FileNotFoundError(
            f"{best_hp_path} not found. Run --step tune first."
        )
    with open(best_hp_path, "r", encoding="utf-8") as f:
        best_meta_map = json.load(f)

    model_name = cfg["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    scenarios = target_scenarios or list(best_meta_map.keys())

    seed_rows = []
    ensemble_rows = []

    for sc_key in scenarios:
        meta = best_meta_map[sc_key]
        bp = meta["best_params"]
        max_seq_len = int(meta["max_seq_length"])

        sc_dir = paths[cfg["scenarios"][sc_key]]
        train_df, val_df, id_col, text_col, label_col = load_phobert_splits(sc_dir, col_cfg)
        if dry_run:
            train_df = train_df.head(64)
            val_df = val_df.head(32)

        train_texts = train_df[text_col].fillna("").astype(str).tolist()
        y_train_ids = [label2id[x] for x in normalize_labels(train_df[label_col])]
        val_texts = val_df[text_col].fillna("").astype(str).tolist()
        y_val_str = normalize_labels(val_df[label_col]).values
        y_val_ids = [label2id[x] for x in y_val_str]

        print(f"\n=== STEP 4.5 MULTI-SEED [{sc_key.upper()}] | seeds={seeds} ===")
        prob_list = []
        f1_list = []

        for s in seeds:
            run_out = train_single_run(
                train_texts=train_texts,
                y_train_ids=y_train_ids,
                val_texts=val_texts,
                y_val_ids=y_val_ids,
                label_order=label_order,
                model_name=model_name,
                pooling=bp.get("pooling", "cls"),
                max_seq_length=max_seq_len,
                lr=float(bp["lr"]),
                batch_size=int(bp["batch_size"]),
                dropout=float(bp["dropout"]),
                loss_type=bp["loss_type"],
                epochs=epochs,
                patience=int(tr_cfg.get("patience", 2)),
                warmup_ratio=float(tr_cfg.get("warmup_ratio", 0.1)),
                scheduler_type=tr_cfg.get("scheduler", "linear"),
                weight_decay=float(tr_cfg.get("weight_decay", 0.01)),
                max_grad_norm=float(tr_cfg.get("max_grad_norm", 1.0)),
                use_fp16=bool(tr_cfg.get("fp16", True)),
                num_workers=int(tr_cfg.get("num_workers", 2)),
                seed=s,
                device=device,
                tokenizer=tokenizer,
            )

            ckpt_dir = os.path.join(paths["models_dir"], sc_key, f"seed_{s}")
            run_out["model"].save_checkpoint(
                ckpt_dir,
                tokenizer=tokenizer,
                extra_meta={
                    "scenario": sc_key,
                    "seed": s,
                    "max_seq_length": max_seq_len,
                    **bp,
                    "best_epoch": run_out["best_epoch"],
                    "val_macro_f1": run_out["val_macro_f1"],
                    "label_order": label_order,
                },
            )
            del run_out["model"]
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            prob_list.append(run_out["val_probs"])
            f1_list.append(run_out["val_macro_f1"])
            sr = run_out["eval_res"]["summary"]
            seed_rows.append(
                {
                    "scenario": sc_key,
                    "seed": s,
                    "best_epoch": run_out["best_epoch"],
                    "val_macro_f1": sr["macro_f1"],
                    "val_weighted_f1": sr["weighted_f1"],
                    "val_accuracy": sr["accuracy"],
                    "f1_negative": sr["f1_negative"],
                    "f1_neutral": sr["f1_neutral"],
                    "f1_positive": sr["f1_positive"],
                    "checkpoint_dir": ckpt_dir,
                }
            )
            print(f"  [Seed {s}] Val Macro-F1 = {sr['macro_f1']:.4f} (ep {run_out['best_epoch']})")

        # Soft Voting Ensemble across seeds
        ens_probs = np.mean(prob_list, axis=0)
        ens_pred_ids = np.argmax(ens_probs, axis=-1)
        ens_pred_str = np.array([label_order[i] for i in ens_pred_ids])
        ens_res = evaluate_predictions(
            y_val_str, ens_pred_str, f"PhoBERT_{sc_key.upper()}_Ensemble", label_order
        )
        es = ens_res["summary"]

        ens_pred_path = os.path.join(
            paths["reports_predictions_dir"], f"phobert_{sc_key}_ensemble_val_predictions.csv"
        )
        _save_val_predictions(
            val_df, id_col, y_val_str, ens_probs, label_order, ens_pred_path
        )

        ensemble_rows.append(
            {
                "scenario": sc_key,
                "n_seeds": len(seeds),
                "mean_macro_f1": round(float(np.mean(f1_list)), 4),
                "std_macro_f1": round(float(np.std(f1_list)), 4),
                "ensemble_macro_f1": es["macro_f1"],
                "ensemble_accuracy": es["accuracy"],
                "ensemble_f1_negative": es["f1_negative"],
                "ensemble_f1_neutral": es["f1_neutral"],
                "ensemble_f1_positive": es["f1_positive"],
            }
        )
        print(
            f"  [SUMMARY {sc_key.upper()}] Mean={np.mean(f1_list):.4f} +/- {np.std(f1_list):.4f} "
            f"| Soft-Voting Ensemble Macro-F1={es['macro_f1']:.4f}"
        )

    tables_dir = paths["reports_tables_dir"]
    seed_df = pd.DataFrame(seed_rows)
    ens_df = pd.DataFrame(ensemble_rows)
    seed_df.to_csv(
        os.path.join(tables_dir, "phobert_multiseed_runs.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    ens_df.to_csv(
        os.path.join(tables_dir, "phobert_multiseed_summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print("\n=== STEP 4.5 MULTI-SEED & ENSEMBLE SUMMARY ===")
    print(ens_df.to_string(index=False))
    return seed_df, ens_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4: PhoBERT Fine-tuning Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phobert_config.yaml",
        help="Path to PhoBERT YAML config",
    )
    parser.add_argument(
        "--step",
        type=str,
        choices=["audit", "tune", "multiseed", "all"],
        default="all",
        help="Pipeline stage to execute",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional subset of scenarios (e.g. --scenarios sc4 sc3)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Quick sanity check on 64 train / 32 val rows for 1 epoch",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.step in ("audit", "all"):
        audit_token_lengths(cfg)
    if args.step in ("tune", "all"):
        run_phobert_tuning(args.config, target_scenarios=args.scenarios, dry_run=args.dry_run)
    if args.step in ("multiseed", "all"):
        run_phobert_multiseed(args.config, target_scenarios=args.scenarios, dry_run=args.dry_run)
