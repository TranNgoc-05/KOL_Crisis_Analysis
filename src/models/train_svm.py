"""
Phase 3: SVM Pipeline & Hyperparameter Tuning on SC1, SC3, SC4.
Uses shared path/config utilities from src/config.py and metrics from src/evaluation/metrics.py.

Run from project root:
    python -m src.models.train_svm --config configs/svm_tuning_config.yaml
"""

import argparse
import itertools
import json
import os
import time
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC, SVC

from src.config import columns_for, load_config
from src.evaluation.metrics import (
    detect_columns,
    evaluate_predictions,
    normalize_labels,
    save_baseline_reports,
    verify_split_audit,
)


def _load_scenario_splits(
    scenario_dir: str,
    col_cfg: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, str, str, str]:
    """Load train.csv and validation.csv for a given scenario directory."""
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


def _extract_decision_scores(
    clf,
    X_val_vec,
    label_order: List[str],
) -> Dict[str, np.ndarray]:
    """Extract per-class decision function scores aligned to label_order."""
    scores = clf.decision_function(X_val_vec)
    classes = list(clf.classes_)
    score_cols = {}
    if scores.ndim == 2:
        for lbl in label_order:
            if lbl in classes:
                idx = classes.index(lbl)
                score_cols[f"score_{lbl}"] = np.round(scores[:, idx], 6)
        sorted_scores = np.sort(scores, axis=1)
        score_cols["decision_margin"] = np.round(
            sorted_scores[:, -1] - sorted_scores[:, -2], 6
        )
    return score_cols


def tune_single_scenario(
    scenario_key: str,
    scenario_dir: str,
    cfg: Dict,
) -> Tuple[Dict, List[Dict], pd.DataFrame, Dict]:
    """
    Perform anti-leakage TF-IDF + LinearSVC Grid Search on a single scenario.
    TF-IDF is fit strictly on train.csv; evaluation & model selection strictly on validation.csv.
    """
    seed = int(cfg.get("seed", 42))
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])
    col_cfg = columns_for(cfg, "svm")
    grid_cfg = cfg["svm_grid"]
    tfidf_grid = grid_cfg["tfidf"]
    svc_grid = grid_cfg["linear_svc"]
    opt_cfg = cfg.get("optional_experiments", {})

    train_df, val_df, id_col, text_col, label_col = _load_scenario_splits(
        scenario_dir, col_cfg
    )
    X_train = train_df[text_col].fillna("").astype(str)
    y_train = normalize_labels(train_df[label_col]).values
    X_val = val_df[text_col].fillna("").astype(str)
    y_val = normalize_labels(val_df[label_col]).values

    print(f"\n--- Tuning Scenario: {scenario_key.upper()} ---")
    print(f"[DATA] Train={len(train_df)} | Val={len(val_df)} | text_col='{text_col}'")

    ngram_list = [tuple(ng) for ng in tfidf_grid.get("ngram_range", [[1, 1], [1, 2], [1, 3]])]
    min_df_list = tfidf_grid.get("min_df", [1, 2, 3, 5])
    sublinear_list = tfidf_grid.get("sublinear_tf", [False, True])
    lowercase = tfidf_grid.get("lowercase", True)

    c_list = svc_grid.get("C", [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
    cw_list = svc_grid.get("class_weight", [None, "balanced"])
    max_iter = int(svc_grid.get("max_iter", 3000))

    logs: List[Dict] = []
    best_score = -1.0
    best_params = None
    t0 = time.time()

    # Outer loop: fit TF-IDF strictly on Train once per vectorizer config
    for ngram_range, min_df, sublinear_tf in itertools.product(
        ngram_list, min_df_list, sublinear_list
    ):
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=sublinear_tf,
            lowercase=lowercase,
        )
        X_train_vec = vectorizer.fit_transform(X_train)
        X_val_vec = vectorizer.transform(X_val)
        vocab_size = len(vectorizer.vocabulary_)

        # Inner loop: LinearSVC
        for C, class_weight in itertools.product(c_list, cw_list):
            clf = LinearSVC(
                C=float(C),
                class_weight=class_weight,
                max_iter=max_iter,
                random_state=seed,
            )
            clf.fit(X_train_vec, y_train)
            y_val_pred = clf.predict(X_val_vec)
            res = evaluate_predictions(
                y_val, y_val_pred, f"SVM_{scenario_key.upper()}", label_order
            )
            val_macro = res["summary"]["macro_f1"]
            n_pred_classes = len(set(y_val_pred))

            logs.append(
                {
                    "scenario": scenario_key,
                    "kernel": "linear",
                    "ngram_range": str(ngram_range),
                    "min_df": min_df,
                    "sublinear_tf": sublinear_tf,
                    "vocab_size": vocab_size,
                    "C": float(C),
                    "class_weight": str(class_weight),
                    "val_macro_f1": val_macro,
                    "val_weighted_f1": res["summary"]["weighted_f1"],
                    "val_accuracy": res["summary"]["accuracy"],
                    "f1_negative": res["summary"].get("f1_negative", 0.0),
                    "f1_neutral": res["summary"].get("f1_neutral", 0.0),
                    "f1_positive": res["summary"].get("f1_positive", 0.0),
                    "n_pred_classes": n_pred_classes,
                }
            )

            if val_macro > best_score:
                best_score = val_macro
                best_params = {
                    "kernel": "linear",
                    "ngram_range": ngram_range,
                    "min_df": min_df,
                    "sublinear_tf": sublinear_tf,
                    "lowercase": lowercase,
                    "C": float(C),
                    "class_weight": class_weight,
                    "max_iter": max_iter,
                    "vocab_size": vocab_size,
                }

        # Optional RBF kernel loop (only if enabled in config)
        if opt_cfg.get("run_rbf_kernel", False) and ngram_range == (1, 2):
            for C, class_weight in itertools.product(
                opt_cfg.get("rbf_C", [1.0, 2.0]), cw_list
            ):
                clf_rbf = SVC(
                    kernel="rbf",
                    C=float(C),
                    class_weight=class_weight,
                    random_state=seed,
                )
                clf_rbf.fit(X_train_vec, y_train)
                y_val_pred = clf_rbf.predict(X_val_vec)
                res = evaluate_predictions(
                    y_val, y_val_pred, f"SVM_{scenario_key.upper()}_RBF", label_order
                )
                val_macro = res["summary"]["macro_f1"]
                logs.append(
                    {
                        "scenario": scenario_key,
                        "kernel": "rbf",
                        "ngram_range": str(ngram_range),
                        "min_df": min_df,
                        "sublinear_tf": sublinear_tf,
                        "vocab_size": vocab_size,
                        "C": float(C),
                        "class_weight": str(class_weight),
                        "val_macro_f1": val_macro,
                        "val_weighted_f1": res["summary"]["weighted_f1"],
                        "val_accuracy": res["summary"]["accuracy"],
                        "f1_negative": res["summary"].get("f1_negative", 0.0),
                        "f1_neutral": res["summary"].get("f1_neutral", 0.0),
                        "f1_positive": res["summary"].get("f1_positive", 0.0),
                        "n_pred_classes": len(set(y_val_pred)),
                    }
                )
                if val_macro > best_score:
                    best_score = val_macro
                    best_params = {
                        "kernel": "rbf",
                        "ngram_range": ngram_range,
                        "min_df": min_df,
                        "sublinear_tf": sublinear_tf,
                        "lowercase": lowercase,
                        "C": float(C),
                        "class_weight": class_weight,
                        "vocab_size": vocab_size,
                    }

    # Refit clean standalone Pipeline strictly on Train (Decision 3.3: do NOT merge Val)
    best_tfidf = TfidfVectorizer(
        ngram_range=best_params["ngram_range"],
        min_df=best_params["min_df"],
        sublinear_tf=best_params["sublinear_tf"],
        lowercase=best_params["lowercase"],
    )
    if best_params["kernel"] == "linear":
        best_clf = LinearSVC(
            C=best_params["C"],
            class_weight=best_params["class_weight"],
            max_iter=best_params["max_iter"],
            random_state=seed,
        )
    else:
        best_clf = SVC(
            kernel="rbf",
            C=best_params["C"],
            class_weight=best_params["class_weight"],
            random_state=seed,
        )

    best_pipeline = Pipeline([("tfidf", best_tfidf), ("clf", best_clf)])
    best_pipeline.fit(X_train, y_train)

    # Check train Macro-F1 for overfitting visibility (Phase 5 prep)
    y_train_pred = best_pipeline.predict(X_train)
    train_res = evaluate_predictions(
        y_train, y_train_pred, f"SVM_{scenario_key.upper()}_Train", label_order
    )
    train_macro_f1 = train_res["summary"]["macro_f1"]

    # Re-predict on Validation using saved pipeline to guarantee exact reproducibility
    y_val_pred_final = best_pipeline.predict(X_val)
    final_eval_res = evaluate_predictions(
        y_val,
        y_val_pred_final,
        f"Tuned_SVM_{scenario_key.upper()}",
        label_order,
    )
    final_eval_res["summary"]["train_macro_f1"] = train_macro_f1
    final_eval_res["summary"]["train_val_gap"] = round(
        train_macro_f1 - final_eval_res["summary"]["macro_f1"], 4
    )
    final_eval_res["summary"]["best_params"] = (
        f"kernel={best_params['kernel']}, ng={best_params['ngram_range']}, "
        f"min_df={best_params['min_df']}, sublinear={best_params['sublinear_tf']}, "
        f"C={best_params['C']}, cw={best_params['class_weight']}"
    )

    # Save model artifact
    models_dir = cfg["paths"]["models_dir"]
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, f"{scenario_key}_svm_best.joblib")
    joblib.dump(best_pipeline, model_path)

    # Save Validation predictions + decision scores for Phase 5
    X_val_vec_best = best_pipeline.named_steps["tfidf"].transform(X_val)
    score_cols = _extract_decision_scores(
        best_pipeline.named_steps["clf"], X_val_vec_best, label_order
    )
    pred_dict = {
        "y_true": y_val,
        "y_pred": y_val_pred_final,
        **score_cols,
    }
    pred_df = pd.DataFrame(pred_dict)
    if id_col and id_col in val_df.columns:
        pred_df.insert(0, id_col, val_df[id_col].values)

    pred_dir = cfg["paths"]["reports_predictions_dir"]
    os.makedirs(pred_dir, exist_ok=True)
    pred_path = os.path.join(pred_dir, f"svm_{scenario_key}_val_predictions.csv")
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

    elapsed = time.time() - t0
    print(
        f"[BEST {scenario_key.upper()}] Val Macro-F1={final_eval_res['summary']['macro_f1']:.4f} "
        f"(Train={train_macro_f1:.4f}) | {final_eval_res['summary']['best_params']} "
        f"| Elapsed: {elapsed:.1f}s"
    )
    print(f"[SAVED] Model -> {model_path}")

    best_meta = {
        "scenario": scenario_key,
        "model_path": model_path,
        "predictions_path": pred_path,
        "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_params.items()},
        "val_macro_f1": final_eval_res["summary"]["macro_f1"],
        "train_macro_f1": train_macro_f1,
        "predicted_classes": sorted(list(set(y_val_pred_final))),
    }
    return final_eval_res, logs, pred_df, best_meta


def run_char_ngram_ablation(
    cfg: Dict,
    best_meta_map: Dict[str, Dict],
) -> pd.DataFrame:
    """
    Optional Decision 3.1 experiment:
    Compare Word(1,2) vs Word(1,2) + Char_wb(3,5) on SC1 and SC3 using each scenario's best C & class_weight.
    """
    seed = int(cfg.get("seed", 42))
    label_order = cfg.get("labels", {}).get("order", ["negative", "neutral", "positive"])
    col_cfg = columns_for(cfg, "svm")
    opt_cfg = cfg.get("optional_experiments", {})
    target_scenarios = opt_cfg.get("char_ngram_scenarios", ["sc1", "sc3"])
    char_ng = tuple(opt_cfg.get("char_ngram_range", [3, 5]))
    char_min_df = int(opt_cfg.get("char_min_df", 3))

    rows = []
    for sc in target_scenarios:
        if sc not in cfg["scenarios"]:
            continue
        sc_dir = cfg["paths"][cfg["scenarios"][sc]]
        train_df, val_df, _, text_col, label_col = _load_scenario_splits(sc_dir, col_cfg)
        X_train = train_df[text_col].fillna("").astype(str)
        y_train = normalize_labels(train_df[label_col]).values
        X_val = val_df[text_col].fillna("").astype(str)
        y_val = normalize_labels(val_df[label_col]).values

        bp = best_meta_map[sc]["best_params"]
        union = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=bp["min_df"],
                        sublinear_tf=bp["sublinear_tf"],
                        lowercase=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=char_ng,
                        min_df=char_min_df,
                        sublinear_tf=bp["sublinear_tf"],
                        lowercase=True,
                    ),
                ),
            ]
        )
        pipe = Pipeline(
            [
                ("features", union),
                (
                    "clf",
                    LinearSVC(
                        C=bp["C"],
                        class_weight=bp["class_weight"],
                        max_iter=3000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_val)
        res = evaluate_predictions(y_val, pred, f"SVM_{sc.upper()}_WordChar", label_order)
        rows.append(
            {
                "scenario": sc,
                "word_only_best_macro_f1": best_meta_map[sc]["val_macro_f1"],
                "word_plus_char_macro_f1": res["summary"]["macro_f1"],
                "delta_macro_f1": round(
                    res["summary"]["macro_f1"] - best_meta_map[sc]["val_macro_f1"], 4
                ),
                "f1_negative": res["summary"]["f1_negative"],
                "f1_neutral": res["summary"]["f1_neutral"],
                "f1_positive": res["summary"]["f1_positive"],
            }
        )

    ablation_df = pd.DataFrame(rows)
    out_path = os.path.join(
        cfg["paths"]["reports_tables_dir"], "svm_char_ngram_ablation.csv"
    )
    ablation_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print("\n=== OPTIONAL WORD + CHAR N-GRAM ABLATION ===")
    print(ablation_df.to_string(index=False))
    return ablation_df


def plot_scenario_comparison(
    summary_df: pd.DataFrame,
    output_path: str,
    baseline_svm_f1: float = None,
) -> None:
    """Plot Macro-F1 and per-class F1 comparison across SC1, SC3, SC4."""
    metrics = ["macro_f1", "f1_negative", "f1_neutral", "f1_positive"]
    metric_labels = ["Macro-F1", "F1 Negative", "F1 Neutral", "F1 Positive"]
    x = np.arange(len(summary_df))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10, 5.2))
    colors = ["#1f4e79", "#c0392b", "#7f8c8d", "#27ae60"]

    for i, (m, lbl, col) in enumerate(zip(metrics, metric_labels, colors)):
        vals = summary_df[m].values
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    if baseline_svm_f1 is not None:
        ax.axhline(
            baseline_svm_f1,
            color="#d35400",
            linestyle="--",
            linewidth=1.5,
            label=f"Baseline 1 SVM SC1 ({baseline_svm_f1:.4f})",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["model"].values, fontsize=10, fontweight="bold")
    ax.set_ylabel("F1-Score (Validation - 100% Human)")
    ax.set_title(
        "Phase 3: Tuned Linear SVM Performance Across Scenarios (SC1 vs SC3 vs SC4)",
        fontweight="bold",
    )
    ax.set_ylim(0, min(1.0, float(summary_df[metrics].values.max()) + 0.15))
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_svm_tuning(config_path: str = "configs/svm_tuning_config.yaml"):
    cfg = load_config(config_path)
    paths = cfg["paths"]

    # 1. Verify split audit
    audit = verify_split_audit(paths["audit_file"])
    print(f"[AUDIT PASS] Seed={audit['seed']} | Eligible={audit['eligible']}")

    all_results = []
    all_logs = []
    best_meta_map = {}

    for sc_key, dir_key in cfg["scenarios"].items():
        sc_dir = paths[dir_key]
        eval_res, logs, _, best_meta = tune_single_scenario(sc_key, sc_dir, cfg)
        all_results.append(eval_res)
        all_logs.extend(logs)
        best_meta_map[sc_key] = best_meta

    # 2. Save grid search logs & best metadata JSON
    tables_dir = paths["reports_tables_dir"]
    figures_dir = paths["reports_figures_dir"]
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    logs_df = pd.DataFrame(all_logs).sort_values(
        by=["scenario", "val_macro_f1"], ascending=[True, False]
    )
    logs_path = os.path.join(tables_dir, "svm_grid_search_logs.csv")
    logs_df.to_csv(logs_path, index=False, encoding="utf-8-sig")

    meta_path = os.path.join(tables_dir, "svm_best_hyperparams.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(best_meta_map, f, indent=2, ensure_ascii=False)

    # 3. Save summary, per-class metrics, and confusion matrices
    summary_df, per_class_df = save_baseline_reports(
        all_results,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        prefix="svm_tuned",
    )

    # Read Baseline 1 Macro-F1 for comparison & exit criteria
    baseline_f1 = None
    baseline_file = paths.get("baseline_summary_file")
    if baseline_file and os.path.exists(baseline_file):
        b_df = pd.read_csv(baseline_file)
        match = b_df.loc[b_df["model"] == "Baseline1_LinearSVM_SC1", "macro_f1"]
        if len(match) > 0:
            baseline_f1 = float(match.values[0])

    # Plot comparison chart
    comp_fig_path = os.path.join(figures_dir, "svm_scenario_comparison.png")
    plot_scenario_comparison(summary_df, comp_fig_path, baseline_svm_f1=baseline_f1)

    # Optional Char N-grams ablation
    if cfg.get("optional_experiments", {}).get("run_char_ngram_ablation", False):
        run_char_ngram_ablation(cfg, best_meta_map)

    print("\n=== PHASE 3 TUNED SVM VALIDATION SUMMARY ===")
    display_cols = [
        "model",
        "macro_f1",
        "train_macro_f1",
        "train_val_gap",
        "weighted_f1",
        "accuracy",
        "f1_negative",
        "f1_neutral",
        "f1_positive",
    ]
    print(summary_df[display_cols].to_string(index=False))

    # 4. Exit Criteria Check (Phase 3 -> Phase 4)
    print("\n=== PHASE 3 EXIT CRITERIA CHECK ===")
    all_saved = all(os.path.exists(m["model_path"]) for m in best_meta_map.values())
    all_3_classes = all(len(m["predicted_classes"]) == 3 for m in best_meta_map.values())
    sc1_tuned_f1 = best_meta_map["sc1"]["val_macro_f1"]
    beats_baseline = (baseline_f1 is None) or (sc1_tuned_f1 > baseline_f1)

    print(f"1. All 3 models saved (SC1, SC3, SC4): {'PASS' if all_saved else 'FAIL'}")
    if baseline_f1 is not None:
        print(
            f"2. SC1 Tuned Macro-F1 ({sc1_tuned_f1:.4f}) > Baseline 1 ({baseline_f1:.4f}): "
            f"{'PASS' if beats_baseline else 'FAIL'} (delta={sc1_tuned_f1 - baseline_f1:+.4f})"
        )
    else:
        print(
            f"2. SC1 Tuned Macro-F1 = {sc1_tuned_f1:.4f} "
            "(baseline_validation_summary.csv not found for auto-compare)"
        )
    print(
        f"3. All 3 models predict all 3 classes (no degeneracy): "
        f"{'PASS' if all_3_classes else 'FAIL'}"
    )

    if all_saved and beats_baseline and all_3_classes:
        print(
            "\n[EXIT CRITERIA PASS] Phase 3 completed! Ready for Phase 4 (PhoBERT Fine-tuning)."
        )
    else:
        print(
            "\n[EXIT CRITERIA WARNING] Please inspect the failed check(s) above before moving to Phase 4."
        )

    return summary_df, per_class_df, logs_df, best_meta_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 3 SVM Pipeline & Grid Search.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/svm_tuning_config.yaml",
        help="Path to SVM tuning YAML config",
    )
    args = parser.parse_args()
    run_svm_tuning(args.config)
