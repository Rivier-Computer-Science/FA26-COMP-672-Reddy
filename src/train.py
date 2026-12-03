import json
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.dataset import MODEL_NAME, MODEL_REVISION, GoEmotionsDataset, compute_class_weights, get_tokenizer,validate_text_input

from src.model import DistilBertEmotionClassifier
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Experimental Configuration (Recorded for Rubric Reproducibility)
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT/ "outputs" /"distilbert"
SEEDS = [42, 100, 2026]
MODES = ["frozen", "top2"]
BATCH_SIZE = 32
MAX_LENGTH = 64
EPOCHS = 4
# Feature extraction (frozen) uses standard MLP lr; partial fine-tuning (top2) uses smaller Transformer lr
LEARNING_RATES = {"frozen": 1e-3, "top2": 5e-5}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_epoch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, macro_f1, acc


def train_single_run(
    mode: str,
    seed: int,
    train_dataset: GoEmotionsDataset,
    val_dataset: GoEmotionsDataset,
    class_weights: torch.Tensor,
    device: torch.device,
) -> dict:
    set_seed(seed)
    run_dir = os.path.join(OUTPUT_DIR, f"{mode}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = DistilBertEmotionClassifier(freeze_mode=mode).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    lr = LEARNING_RATES[mode]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_f1 = -1.0
    history = []
    start_time = time.perf_counter()

    print(f"\n--- Training Mode: {mode.upper()} | Seed: {seed} | LR: {lr} | Device: {device} ---")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * labels.size(0)

        train_loss = train_loss_sum / len(train_dataset)
        val_loss, val_macro_f1, val_acc = evaluate_epoch(model, val_loader, criterion, device)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_macro_f1": round(float(val_macro_f1), 4),
            "val_accuracy": round(float(val_acc), 4),
        })
        print(
            f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Macro F1: {val_macro_f1:.4f} | Val Acc: {val_acc:.4f}"
        )

        # Save best checkpoint strictly based on validation Macro F1
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))

    train_seconds = time.perf_counter() - start_time
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    run_summary = {
        "mode": mode,
        "seed": seed,
        "learning_rate": lr,
        "best_val_macro_f1": round(float(best_val_f1), 4),
        "train_time_seconds": round(train_seconds, 2),
        "peak_gpu_memory_mb": round(peak_mem_mb, 2),
        "param_summary": model.parameter_summary(),
        "history": history,
    }
    with open(os.path.join(run_dir, "run_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    return run_summary


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hardware_name = (
        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    )

    tokenizer = get_tokenizer()
    train_csv = os.path.join(DATA_DIR, "data_train.csv")
    val_csv = os.path.join(DATA_DIR, "data_validation.csv")

    train_dataset = GoEmotionsDataset(train_csv, tokenizer, max_length=MAX_LENGTH)
    val_dataset = GoEmotionsDataset(val_csv, tokenizer, max_length=MAX_LENGTH)
    class_weights = compute_class_weights(train_csv)

    all_runs = []
    aggregate_summary = {}

    for mode in MODES:
        mode_runs = []
        for seed in SEEDS:
            res = train_single_run(
                mode, seed, train_dataset, val_dataset, class_weights, device
            )
            mode_runs.append(res)
            all_runs.append(res)

        f1_scores = [r["best_val_macro_f1"] for r in mode_runs]
        times = [r["train_time_seconds"] for r in mode_runs]
        aggregate_summary[mode] = {
            "val_macro_f1_mean": round(float(np.mean(f1_scores)), 4),
            "val_macro_f1_std": round(float(np.std(f1_scores)), 4),
            "avg_train_time_seconds": round(float(np.mean(times)), 2),
            "peak_gpu_memory_mb": max(r["peak_gpu_memory_mb"] for r in mode_runs),
        }

    master_payload = {
        "model_identifier": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "hardware": hardware_name,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "epochs": EPOCHS,
        "seeds": SEEDS,
        "class_weights": [round(float(w), 4) for w in class_weights.tolist()],
        "aggregate_validation_summary": aggregate_summary,
        "individual_runs": all_runs,
    }

    summary_path = os.path.join(OUTPUT_DIR, "training_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(master_payload, f, indent=2)

    print("\n=== Multi-Seed Validation Summary ===")
    print(json.dumps(aggregate_summary, indent=2))


if __name__ == "__main__":
    main()
