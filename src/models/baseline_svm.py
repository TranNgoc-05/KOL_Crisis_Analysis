"""
Phase 2: Baseline 0 (Dummy) & Baseline 1 (Default Linear SVM on SC1).
Run from project root:
    python -m src.models.baseline_svm --config configs/baseline_config.yaml
"""

import argparse
import os
from src.config import load_config, columns_for
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.evaluation.metrics import (
    load_train_validation,
    evaluate_predictions,
    normalize_labels,
    save_baseline_reports,
    verify_split_audit,
)


def run_svm_baselines(config_path: str = "configs/baseline_config.yaml"):
    cfg = load_config(config_path)
    seed = cfg.get("seed", 42)
    paths = cfg["paths"]
    col_cfg = columns_for(cfg, "svm")
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])

    # 1. Verify split audit
    audit = verify_split_audit(paths["audit_file"])
    print(f"[AUDIT PASS] Seed={audit.get('seed', 'unknown')} | Eligible: {audit.get('eligible', 'unknown')}")

    # 2. Load SC1 SVM train & validation
    train_df, val_df, id_col, text_col, label_col = load_train_validation(
        paths["sc1_svm_dir"], col_cfg, label_order, "svm")
    print(f"[COLUMNS] id={id_col}, text={text_col}, label={label_col}")
    print(f"[DATA] Train={len(train_df)} rows | Validation={len(val_df)} rows")

    X_train = train_df[text_col].fillna("").astype(str)
    y_train = normalize_labels(train_df[label_col])
    X_val = val_df[text_col].fillna("").astype(str)
    y_val = normalize_labels(val_df[label_col])

    results = []
    os.makedirs(paths["reports_predictions_dir"], exist_ok=True)
    os.makedirs(paths["models_dir"], exist_ok=True)

    # --- Baseline 0a: Dummy Majority (Most Frequent) ---
    dummy_mf = DummyClassifier(strategy="most_frequent")
    dummy_mf.fit(X_train, y_train)
    pred_mf = dummy_mf.predict(X_val)
    res_mf = evaluate_predictions(y_val, pred_mf, "Baseline0_Dummy_Majority", label_order)
    results.append(res_mf)

    # --- Baseline 0b: Dummy Stratified ---
    dummy_st = DummyClassifier(strategy="stratified", random_state=seed)
    dummy_st.fit(X_train, y_train)
    pred_st = dummy_st.predict(X_val)
    res_st = evaluate_predictions(y_val, pred_st, "Baseline0_Dummy_Stratified", label_order)
    results.append(res_st)

    # --- Baseline 1: Default Linear SVM + TF-IDF (1-gram) on SC1 ---
    tfidf_cfg = cfg["baseline_svm"]["tfidf"]
    svc_cfg = cfg["baseline_svm"]["linear_svc"]

    svm_pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=tuple(tfidf_cfg.get("ngram_range", [1, 1])),
                    lowercase=tfidf_cfg.get("lowercase", True),
                    sublinear_tf=tfidf_cfg.get("sublinear_tf", False),
                ),
            ),
            (
                "clf",
                LinearSVC(
                    C=svc_cfg.get("C", 1.0),
                    class_weight=svc_cfg.get("class_weight", None),
                    max_iter=svc_cfg.get("max_iter", 2000),
                    random_state=seed,
                ),
            ),
        ]
    )

    svm_pipeline.fit(X_train, y_train)
    pred_svm = svm_pipeline.predict(X_val)
    res_svm = evaluate_predictions(y_val, pred_svm, "Baseline1_LinearSVM_SC1", label_order)
    results.append(res_svm)

    # Save Baseline 1 model artifact
    model_out = os.path.join(paths["models_dir"], "sc1_linear_svm_default.joblib")
    joblib.dump(svm_pipeline, model_out)
    joblib.dump(dummy_mf, os.path.join(paths["models_dir"], "dummy_majority.joblib"))
    joblib.dump(dummy_st, os.path.join(paths["models_dir"], "dummy_stratified.joblib"))

    # Save Validation predictions for downstream error analysis
    pred_df = pd.DataFrame(
        {
            "y_true": y_val,
            "pred_dummy_majority": pred_mf,
            "pred_dummy_stratified": pred_st,
            "pred_svm_sc1": pred_svm,
        }
    )
    if id_col and id_col in val_df.columns:
        pred_df.insert(0, id_col, val_df[id_col].values)

    pred_out = os.path.join(paths["reports_predictions_dir"], "baseline_svm_val_predictions.csv")
    pred_df.to_csv(pred_out, index=False, encoding="utf-8-sig")

    # Save tables & confusion matrix figures
    summary_df, per_class_df = save_baseline_reports(
        results,
        tables_dir=paths["reports_tables_dir"],
        figures_dir=paths["reports_figures_dir"],
        prefix="baseline",
    )

    print("\n=== PHASE 2 BASELINE VALIDATION SUMMARY ===")
    print(summary_df.to_string(index=False))

    # Exit criteria check
    svm_f1 = res_svm["summary"]["macro_f1"]
    dummy_best = max(res_mf["summary"]["macro_f1"], res_st["summary"]["macro_f1"])
    if svm_f1 > dummy_best:
        print(
            f"\n[EXIT CRITERIA PASS] Baseline 1 Macro-F1 ({svm_f1:.4f}) "
            f"> Best Dummy ({dummy_best:.4f}). Ready for Phase 3!"
        )
    else:
        print(
            f"\n[WARNING] Baseline 1 Macro-F1 ({svm_f1:.4f}) did not beat Dummy ({dummy_best:.4f})."
        )

    return summary_df, per_class_df, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 2 Dummy & Linear SVM Baselines.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/baseline_config.yaml",
        help="Path to baseline YAML config",
    )
    args = parser.parse_args()
    run_svm_baselines(args.config)
