"""
Phase 4 Utilities: Seeding, Step 4.1 Token Length & Segmentation Audit,
PhoBERT Classifier (CLS / Mean Pooling + Dropout), and Visualization Helpers.
"""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.config import columns_for
from src.evaluation.metrics import detect_columns, normalize_labels


def set_all_seeds(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_phobert_splits(
    scenario_dir: str,
    col_cfg: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[str], str, str]:
    """Load train.csv and validation.csv for a PhoBERT scenario directory."""
    train_path = os.path.join(scenario_dir, "train.csv")
    val_path = os.path.join(scenario_dir, "validation.csv")
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(
            f"Missing train.csv or validation.csv in {scenario_dir}"
        )

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    id_col, text_col, label_col = detect_columns(
        train_df,
        id_col=col_cfg.get("id_col"),
        text_col=col_cfg.get("text_col"),
        label_col=col_cfg.get("label_col"),
    )
    return train_df, val_df, id_col, text_col, label_col


def compute_class_weights(y_train: List[int], num_classes: int) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights: N / (K * count_c)."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total = float(len(y_train))
    weights = total / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


class PhoBERTDataset(Dataset):
    """Tokenized PyTorch Dataset for PhoBERT sequence classification."""

    def __init__(
        self,
        texts: List[str],
        labels: Optional[List[int]],
        tokenizer,
        max_length: int = 128,
    ):
        self.texts = [str(t) if pd.notna(t) else "" for t in texts]
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class PhoBERTClassifier(nn.Module):
    """
    PhoBERT backbone + CLS or Mean Pooling + Dropout + 3-class Linear Head.
    Supports saving/loading full checkpoint + metadata for Phase 5 & Phase 6.
    """

    def __init__(
        self,
        model_name: str = "vinai/phobert-base-v2",
        num_labels: int = 3,
        dropout: float = 0.1,
        pooling: str = "cls",
    ):
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        self.dropout_rate = dropout
        self.pooling = pooling.lower()
        if self.pooling not in ("cls", "mean"):
            raise ValueError(f"Unsupported pooling='{pooling}'. Use 'cls' or 'mean'.")

        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # [B, L, H]
        if self.pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
            summed = torch.sum(hidden * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
        logits = self.classifier(self.dropout(pooled))
        return logits

    def save_checkpoint(
        self,
        save_dir: str,
        tokenizer,
        extra_meta: Optional[Dict] = None,
    ) -> None:
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_dir, "model_state.pt"))
        tokenizer.save_pretrained(save_dir)
        meta = {
            "model_name": self.model_name,
            "num_labels": self.num_labels,
            "dropout": self.dropout_rate,
            "pooling": self.pooling,
        }
        if extra_meta:
            meta.update(extra_meta)
        with open(os.path.join(save_dir, "checkpoint_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_checkpoint(cls, save_dir: str, device: torch.device):
        meta_path = os.path.join(save_dir, "checkpoint_meta.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        model = cls(
            model_name=meta["model_name"],
            num_labels=meta["num_labels"],
            dropout=meta["dropout"],
            pooling=meta["pooling"],
        )
        state = torch.load(
            os.path.join(save_dir, "model_state.pt"),
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(save_dir)
        return model, tokenizer, meta


def audit_token_lengths(cfg: Dict) -> Tuple[pd.DataFrame, int]:
    """
    Step 4.1: Verify Vietnamese word segmentation ('_') and measure subword token
    length distributions across SC1, SC3, SC4 using vinai/phobert-base-v2 tokenizer.
    Decision 4.3: Select max_seq_length=128 if all p99 <= 128, else 256.
    """
    paths = cfg["paths"]
    col_cfg = columns_for(cfg, "phobert")
    model_name = cfg["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    rows = []
    train_lengths_map = {}

    print(f"\n=== STEP 4.1: PHOBERT SEGMENTATION & TOKEN LENGTH AUDIT ({model_name}) ===")
    for sc_key, dir_key in cfg["scenarios"].items():
        sc_dir = paths[dir_key]
        train_df, val_df, _, text_col, _ = load_phobert_splits(sc_dir, col_cfg)

        for split_name, df in [("train", train_df), ("validation", val_df)]:
            texts = df[text_col].fillna("").astype(str).tolist()
            has_underscore_pct = float(np.mean(["_" in t for t in texts]) * 100.0)

            enc = tokenizer(
                texts,
                add_special_tokens=True,
                truncation=False,
                padding=False,
            )
            lengths = np.array([len(ids) for ids in enc["input_ids"]], dtype=np.int32)
            if split_name == "train":
                train_lengths_map[sc_key] = lengths

            rows.append(
                {
                    "scenario": sc_key,
                    "split": split_name,
                    "rows": len(texts),
                    "pct_with_underscore": round(has_underscore_pct, 2),
                    "min_len": int(lengths.min()),
                    "median_len": float(np.median(lengths)),
                    "p95_len": float(np.percentile(lengths, 95)),
                    "p99_len": float(np.percentile(lengths, 99)),
                    "max_len": int(lengths.max()),
                    "pct_gt_128": round(float(np.mean(lengths > 128) * 100.0), 2),
                    "pct_gt_256": round(float(np.mean(lengths > 256) * 100.0), 2),
                }
            )

        sample_preview = train_df[text_col].dropna().astype(str).head(2).tolist()
        print(f"[{sc_key.upper()}] Sample segmented text: {sample_preview}")

    audit_df = pd.DataFrame(rows)
    train_p99_max = float(audit_df.loc[audit_df["split"] == "train", "p99_len"].max())
    recommended_max_len = 128 if train_p99_max <= 128 else 256

    tables_dir = paths["reports_tables_dir"]
    figures_dir = paths["reports_figures_dir"]
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    out_csv = os.path.join(tables_dir, "phobert_token_length_audit.csv")
    audit_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Plot token length histogram for Train sets
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    colors = {"sc1": "#1f77b4", "sc3": "#ff7f0e", "sc4": "#2ca02c"}
    for sc_key, lengths in train_lengths_map.items():
        clipped = np.clip(lengths, 0, 280)
        p99 = np.percentile(lengths, 99)
        ax.hist(
            clipped,
            bins=45,
            alpha=0.45,
            label=f"{sc_key.upper()} (p99={p99:.0f}, max={lengths.max()})",
            color=colors.get(sc_key, None),
        )
    ax.axvline(128, color="#c0392b", linestyle="--", linewidth=1.6, label="Threshold = 128")
    ax.axvline(256, color="#8e44ad", linestyle=":", linewidth=1.6, label="PhoBERT Max = 256")
    ax.set_xlabel("Subword Token Length (clipped at 280 for display)")
    ax.set_ylabel("Number of Train Comments")
    ax.set_title(
        f"Step 4.1: PhoBERT Subword Length Distribution (Recommended max_seq_length={recommended_max_len})",
        fontweight="bold",
    )
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        os.path.join(figures_dir, "phobert_token_length_dist.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(audit_df.to_string(index=False))
    print(
        f"\n[DECISION 4.3] Max Train p99 = {train_p99_max:.1f} -> "
        f"Recommended max_seq_length = {recommended_max_len}"
    )
    return audit_df, recommended_max_len


def plot_learning_curves(
    history_map: Dict[str, List[Dict]],
    output_path: str,
) -> None:
    """Plot Training Loss, Validation Loss, and Validation Macro-F1 per scenario."""
    n = len(history_map)
    fig, axes = plt.subplots(n, 2, figsize=(11.5, 3.8 * n), squeeze=False)

    for row_idx, (sc_key, hist) in enumerate(history_map.items()):
        epochs = [h["epoch"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        va_loss = [h["val_loss"] for h in hist]
        va_f1 = [h["val_macro_f1"] for h in hist]
        best_idx = int(np.argmax(va_f1))

        # Left: Losses
        ax_l = axes[row_idx, 0]
        ax_l.plot(epochs, tr_loss, marker="o", label="Train Loss", color="#2980b9")
        ax_l.plot(epochs, va_loss, marker="s", label="Val Loss", color="#c0392b")
        ax_l.axvline(epochs[best_idx], color="#27ae60", linestyle="--", alpha=0.7, label="Best Checkpoint")
        ax_l.set_title(f"PhoBERT {sc_key.upper()} — Loss Curve", fontweight="bold")
        ax_l.set_xlabel("Epoch")
        ax_l.set_ylabel("Loss")
        ax_l.legend()
        ax_l.grid(linestyle=":", alpha=0.5)

        # Right: Validation Macro-F1
        ax_r = axes[row_idx, 1]
        ax_r.plot(epochs, va_f1, marker="o", color="#27ae60", linewidth=2, label="Val Macro-F1")
        ax_r.scatter(
            [epochs[best_idx]],
            [va_f1[best_idx]],
            color="#e67e22",
            s=80,
            zorder=5,
            label=f"Best={va_f1[best_idx]:.4f} (ep {epochs[best_idx]})",
        )
        ax_r.set_title(f"PhoBERT {sc_key.upper()} — Validation Macro-F1", fontweight="bold")
        ax_r.set_xlabel("Epoch")
        ax_r.set_ylabel("Macro-F1")
        ax_r.legend()
        ax_r.grid(linestyle=":", alpha=0.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_phobert_vs_svm(
    phobert_summary_df: pd.DataFrame,
    svm_summary_path: Optional[str],
    output_path: str,
) -> None:
    """Plot side-by-side Validation Macro-F1: Tuned SVM vs Tuned PhoBERT across scenarios."""
    if not svm_summary_path or not os.path.exists(svm_summary_path):
        return
    svm_df = pd.read_csv(svm_summary_path)

    scenarios = []
    svm_scores = []
    pb_scores = []
    for _, row in phobert_summary_df.iterrows():
        model_name = str(row["model"])
        sc = model_name.split("_")[-1].upper()
        svm_match = svm_df.loc[svm_df["model"].str.upper().str.endswith(f"_{sc}"), "macro_f1"]
        if len(svm_match) > 0:
            scenarios.append(sc)
            svm_scores.append(float(svm_match.values[0]))
            pb_scores.append(float(row["macro_f1"]))

    if not scenarios:
        return

    x = np.arange(len(scenarios))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    b1 = ax.bar(x - width / 2, svm_scores, width, label="Tuned Linear SVM (Phase 3)", color="#7f8c8d")
    b2 = ax.bar(x + width / 2, pb_scores, width, label="Tuned PhoBERT-base-v2 (Phase 4)", color="#1f4e79")

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=11, fontweight="bold")
    ax.set_ylabel("Validation Macro-F1 (100% Human)")
    ax.set_title("Phase 3 vs Phase 4: Tuned SVM vs Tuned PhoBERT Across Scenarios", fontweight="bold")
    ax.set_ylim(0, min(1.0, max(svm_scores + pb_scores) + 0.14))
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
