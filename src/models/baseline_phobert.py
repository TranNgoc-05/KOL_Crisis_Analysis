"""
Phase 2 (OPTIONAL - Step 2.3): Baseline 2 (Default PhoBERT-base-v2 on SC1).
Requires GPU + transformers + torch.
Run from project root:
    python -m src.models.baseline_phobert --config configs/baseline_config.yaml
"""

import argparse
import inspect
import os
from src.config import load_config, columns_for
from sklearn.metrics import f1_score
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.evaluation.metrics import (
    load_train_validation,
    verify_branch_alignment,
    evaluate_predictions,
    normalize_labels,
    save_baseline_reports,
    verify_split_audit,
)


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def run_phobert_baseline(config_path: str = "configs/baseline_config.yaml"):
    cfg = load_config(config_path)
    if not torch.cuda.is_available():
        raise RuntimeError("Optional PhoBERT baseline requires CUDA GPU")

    seed = cfg.get("seed", 42)
    set_seed(seed)
    paths = cfg["paths"]
    col_cfg = columns_for(cfg, "phobert")
    pb_cfg = cfg["baseline_phobert"]
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])
    label2id = {lbl: i for i, lbl in enumerate(label_order)}
    id2label = {i: lbl for i, lbl in enumerate(label_order)}

    verify_split_audit(paths["audit_file"])

    bundle = load_train_validation(paths["sc1_phobert_dir"], col_cfg, label_order, "phobert")
    svm_bundle = load_train_validation(paths["sc1_svm_dir"], columns_for(cfg, "svm"), label_order, "svm")
    verify_branch_alignment(svm_bundle, bundle)
    train_df, val_df, id_col, text_col, label_col = bundle

    X_train = train_df[text_col].fillna("").astype(str).tolist()
    y_train = [label2id[x] for x in normalize_labels(train_df[label_col])]
    X_val = val_df[text_col].fillna("").astype(str).tolist()
    y_val_str = normalize_labels(val_df[label_col]).values
    y_val = [label2id[x] for x in y_val_str]

    model_name = pb_cfg.get("model_name", "vinai/phobert-base-v2")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_order),
        id2label=id2label,
        label2id=label2id,
    )

    train_ds = SentimentDataset(X_train, y_train, tokenizer, max_length=pb_cfg.get("max_length", 128))
    val_ds = SentimentDataset(X_val, y_val, tokenizer, max_length=pb_cfg.get("max_length", 128))

    out_dir = os.path.join(paths["models_dir"], "phobert_sc1_default")
    strategy_key = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters else "evaluation_strategy"
    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=pb_cfg.get("epochs", 3),
        per_device_train_batch_size=pb_cfg.get("batch_size", 16),
        per_device_eval_batch_size=pb_cfg.get("batch_size", 16) * 2,
        learning_rate=float(pb_cfg.get("learning_rate", 2e-5)),
        weight_decay=float(pb_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(pb_cfg.get("warmup_ratio", 0.1)),
        **{strategy_key: "epoch"},
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=seed,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
    )

    def compute_metrics(pred):
        logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        return {"macro_f1": f1_score(pred.label_ids, np.argmax(logits, axis=-1), labels=list(range(len(label_order))), average="macro", zero_division=0)}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(os.path.join(out_dir, "best_model"))
    tokenizer.save_pretrained(os.path.join(out_dir, "best_model"))
    trainer.save_state()

    preds_output = trainer.predict(val_ds)
    logits = preds_output.predictions[0] if isinstance(preds_output.predictions, tuple) else preds_output.predictions
    pred_ids = np.argmax(logits, axis=-1)
    pred_str = np.array([id2label[i] for i in pred_ids])

    res_pb = evaluate_predictions(y_val_str, pred_str, "Baseline2_PhoBERT_SC1_Default", label_order)
    summary_df, _ = save_baseline_reports(
        [res_pb],
        tables_dir=paths["reports_tables_dir"],
        figures_dir=paths["reports_figures_dir"],
        prefix="baseline_phobert",
    )

    os.makedirs(paths["reports_predictions_dir"], exist_ok=True)
    pred_df = pd.DataFrame({"y_true": y_val_str, "pred_phobert_sc1": pred_str})
    if id_col and id_col in val_df.columns:
        pred_df.insert(0, id_col, val_df[id_col].values)
    pred_df.to_csv(
        os.path.join(paths["reports_predictions_dir"], "baseline_phobert_val_predictions.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    print("\n=== PHASE 2 OPTIONAL PHOBERT BASELINE SUMMARY ===")
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Optional Phase 2 PhoBERT Baseline.")
    parser.add_argument("--config", type=str, default="configs/baseline_config.yaml")
    args = parser.parse_args()
    run_phobert_baseline(args.config)
