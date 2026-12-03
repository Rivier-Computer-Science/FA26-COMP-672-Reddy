import json
import os
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from src.dataset import GoEmotionsDataset, get_tokenizer
from src.model import DistilBertEmotionClassifier
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

DISTILBERT_DIR = PROJECT_ROOT/"outputs" / "distilbert"
BASELINE_PRED_PATH = PROJECT_ROOT/ "outputs" / "baseline" / "predictions_baseline_test.csv"
TARGET_NAMES = ["Joy", "Anger", "Sadness", "Fear", "Neutral"]
SEEDS = [42, 100, 2026]
MODES = ["frozen", "top2"]
BATCH_SIZE = 32
MAX_LENGTH = 64
BOOTSTRAP_ITERS = 1000
BOOTSTRAP_SEED = 42


def predict_on_test(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_probs = []
    start_time = time.perf_counter()

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    probs_arr = np.vstack(all_probs)
    preds_arr = np.argmax(probs_arr, axis=1)
    latency_per_100 = (elapsed_ms / len(loader.dataset)) * 100.0
    return preds_arr, probs_arr, latency_per_100


def paired_bootstrap_f1_diff(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_iters: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """
    Computes 95% paired bootstrap confidence interval for Macro F1(B) - Macro F1(A).
    Resampling unit: individual held-out test comments (with replacement).
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_iters, dtype=np.float64)

    for i in range(n_iters):
        idx = rng.integers(0, n, size=n)
        f1_a = f1_score(y_true[idx], preds_a[idx], average="macro", zero_division=0)
        f1_b = f1_score(y_true[idx], preds_b[idx], average="macro", zero_division=0)
        diffs[i] = f1_b - f1_a

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "mean_diff_macro_f1": round(float(np.mean(diffs)), 4),
        "ci_95_lower": round(float(ci_low), 4),
        "ci_95_upper": round(float(ci_high), 4),
        "statistically_significant_at_05": bool(ci_low > 0 or ci_high < 0),
        "resampling_unit": "test_comment",
        "iterations": n_iters,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer()
    test_csv = os.path.join(DATA_DIR, "data_test.csv")
    test_dataset = GoEmotionsDataset(test_csv, tokenizer, max_length=MAX_LENGTH)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    y_true = np.array(test_dataset.labels)
    truncation_flags = np.array(
        [test_dataset[i]["was_truncated"].item() for i in range(len(test_dataset))]
    )

    mode_results = {}
    representative_preds = {}
    representative_probs = {}

    # 1. Evaluate all seeds for Frozen and Top-2 Unfrozen models
    for mode in MODES:
        seed_metrics = []
        for seed in SEEDS:
            ckpt_path = os.path.join(DISTILBERT_DIR, f"{mode}_seed{seed}", "best_model.pt")
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

            model = DistilBertEmotionClassifier(freeze_mode=mode).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))

            preds, probs, latency = predict_on_test(model, test_loader, device)
            macro_f1 = f1_score(y_true, preds, average="macro", zero_division=0)
            acc = accuracy_score(y_true, preds)

            seed_metrics.append({
                "seed": seed,
                "test_macro_f1": round(float(macro_f1), 4),
                "test_accuracy": round(float(acc), 4),
                "latency_ms_per_100": round(float(latency), 4),
            })

            # Keep seed 42 predictions for paired bootstrap & error inspection
            if seed == 42:
                representative_preds[mode] = preds
                representative_probs[mode] = probs

        f1_vals = [m["test_macro_f1"] for m in seed_metrics]
        acc_vals = [m["test_accuracy"] for m in seed_metrics]
        lat_vals = [m["latency_ms_per_100"] for m in seed_metrics]

        rep_preds = representative_preds[mode]
        mode_results[mode] = {
            "test_macro_f1_mean": round(float(np.mean(f1_vals)), 4),
            "test_macro_f1_std": round(float(np.std(f1_vals)), 4),
            "test_accuracy_mean": round(float(np.mean(acc_vals)), 4),
            "test_accuracy_std": round(float(np.std(acc_vals)), 4),
            "avg_latency_ms_per_100": round(float(np.mean(lat_vals)), 4),
            "per_seed": seed_metrics,
            "seed42_classification_report": classification_report(
                y_true, rep_preds, target_names=TARGET_NAMES, output_dict=True, zero_division=0
            ),
            "seed42_confusion_matrix": confusion_matrix(y_true, rep_preds).tolist(),
            "seed42_truncated_subset_f1": round(
                float(f1_score(y_true[truncation_flags], rep_preds[truncation_flags], average="macro", zero_division=0)),
                4,
            ) if truncation_flags.any() else None,
            "seed42_untruncated_subset_f1": round(
                float(f1_score(y_true[~truncation_flags], rep_preds[~truncation_flags], average="macro", zero_division=0)),
                4,
            ),
        }

    # 2. Paired Bootstrap Confidence Intervals (Comparing Baseline vs Frozen, and Frozen vs Top2)
    bootstrap_comparisons = {
        "top2_vs_frozen_seed42": paired_bootstrap_f1_diff(
            y_true, representative_preds["frozen"], representative_preds["top2"]
        )
    }

    baseline_df = None
    if os.path.exists(BASELINE_PRED_PATH):
        baseline_df = pd.read_csv(BASELINE_PRED_PATH)
        assert list(baseline_df["id"]) == test_dataset.ids, "Test ID mismatch with baseline!"
        base_preds = baseline_df["pred_label"].to_numpy()
        bootstrap_comparisons["frozen_vs_tfidf_baseline"] = paired_bootstrap_f1_diff(
            y_true, base_preds, representative_preds["frozen"]
        )
        bootstrap_comparisons["top2_vs_tfidf_baseline"] = paired_bootstrap_f1_diff(
            y_true, base_preds, representative_preds["top2"]
        )

    # 3. Export Verifiable Test Predictions CSV (with IDs & Diagnostic Flags)
    out_df = pd.DataFrame({
        "id": test_dataset.ids,
        "text": test_dataset.df["text"],
        "true_label": y_true,
        "true_label_name": [TARGET_NAMES[i] for i in y_true],
        "was_truncated": truncation_flags,
        "pred_frozen_seed42": representative_preds["frozen"],
        "pred_frozen_name": [TARGET_NAMES[i] for i in representative_preds["frozen"]],
        "pred_top2_seed42": representative_preds["top2"],
        "pred_top2_name": [TARGET_NAMES[i] for i in representative_preds["top2"]],
    })
    for idx, name in enumerate(TARGET_NAMES):
        out_df[f"prob_top2_{name.lower()}"] = np.round(representative_probs["top2"][:, idx], 6)

    if baseline_df is not None:
        out_df["pred_tfidf_baseline"] = baseline_df["pred_label"]
        out_df["pred_tfidf_name"] = baseline_df["pred_label_name"]
        out_df["is_tfidf_oov"] = baseline_df["is_oov_boundary"]

    pred_csv_path = os.path.join(DISTILBERT_DIR, "predictions_distilbert_test.csv")
    out_df.to_csv(pred_csv_path, index=False)

    # 4. Extract Candidate Examples for Mandatory Failure Analysis (Rubric Section 5)
    candidates = []
    if baseline_df is not None:
        # Case A: Successes where Top2 DistilBERT got it right and TF-IDF failed
        wins = out_df[(out_df["pred_top2_seed42"] == out_df["true_label"]) & (out_df["pred_tfidf_baseline"] != out_df["true_label"])].head(5)
        for _, r in wins.iterrows():
            candidates.append({"category": "Success_DistilBERT_Beats_TFIDF", **r.to_dict()})

    # Case B: Failures where Top2 DistilBERT misclassified (including truncated comments)
    failures = out_df[out_df["pred_top2_seed42"] != out_df["true_label"]].head(10)
    for _, r in failures.iterrows():
        candidates.append({"category": "Failure_DistilBERT_Error", **r.to_dict()})

    pd.DataFrame(candidates).to_csv(
        os.path.join(DISTILBERT_DIR, "failure_analysis_candidates.csv"), index=False
    )

    # 5. Save Final Evaluation JSON
    eval_summary = {
        "test_set_size": int(len(y_true)),
        "truncated_test_examples_gt_64_tokens": int(truncation_flags.sum()),
        "models": mode_results,
        "paired_bootstrap_95_ci": bootstrap_comparisons,
    }
    eval_json_path = os.path.join(DISTILBERT_DIR, "test_evaluation_summary.json")
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    print("\n=== Locked Test Set Evaluation Summary ===")
    print(json.dumps(eval_summary, indent=2))


if __name__ == "__main__":
    main()