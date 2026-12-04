import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier import SRSSNet


# ============================================================
# Configuration
# ============================================================

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "cicids"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 4096
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

MODEL_DIM = 64
DEPTH = 2
DROPOUT = 0.0

PATIENCE = 5
SEED = 42

NUM_FEATURES = 43
NUM_CLASSES = 2


# ============================================================
# Reproducibility
# ============================================================

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# Dataset
# ============================================================

class MemmapDataset(Dataset):
    def __init__(self, x_path, y_path):
        self.X = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")

        if self.X.ndim != 2:
            raise ValueError(f"Expected 2D X, got {self.X.shape}")

        if self.X.shape[1] != NUM_FEATURES:
            raise ValueError(
                f"Expected {NUM_FEATURES} features, got {self.X.shape[1]}"
            )

        if len(self.X) != len(self.y):
            raise ValueError(
                f"X/y size mismatch: {len(self.X)} vs {len(self.y)}"
            )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = np.array(
            self.X[idx],
            dtype=np.float32,
            copy=True,
        )
        y = np.int64(self.y[idx])

        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


# ============================================================
# Metrics
# ============================================================

def binary_metrics(y_true, y_pred, y_prob):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    accuracy = (tp + tn) / max(len(y_true), 1)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall / max(precision + recall, 1e-12)
    )

    roc_auc = float("nan")
    pr_auc = float("nan")

    try:
        from sklearn.metrics import roc_auc_score, average_precision_score

        if len(np.unique(y_true)) == 2:
            roc_auc = float(roc_auc_score(y_true, y_prob))
            pr_auc = float(average_precision_score(y_true, y_prob))
    except Exception:
        pass

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_true = []
    all_pred = []
    all_prob = []

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(X)
        loss = criterion(logits, y)

        batch_size = y.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        all_true.append(y.cpu().numpy())
        all_pred.append(preds.cpu().numpy())
        all_prob.append(probs.cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)

    metrics = binary_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = total_loss / max(total_samples, 1)

    return metrics


# ============================================================
# Training
# ============================================================

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print()

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    train_ds = MemmapDataset(
        DATA_DIR / "X_train.npy",
        DATA_DIR / "y_train.npy",
    )

    val_ds = MemmapDataset(
        DATA_DIR / "X_val.npy",
        DATA_DIR / "y_val.npy",
    )

    test_ds = MemmapDataset(
        DATA_DIR / "X_test.npy",
        DATA_DIR / "y_test.npy",
    )

    print("Dataset sizes:")
    print(f"Train: {len(train_ds)}")
    print(f"Val:   {len(val_ds)}")
    print(f"Test:  {len(test_ds)}")
    print()

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    y_train = np.asarray(train_ds.y)

    class_counts = np.bincount(
        y_train.astype(np.int64),
        minlength=NUM_CLASSES,
    )

    class_weights = len(y_train) / (
        NUM_CLASSES * class_counts
    )

    print("Training classes:")
    print(f"Benign: {class_counts[0]}")
    print(f"Attack: {class_counts[1]}")
    print(f"Class weights: {class_weights}")
    print()

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_ds,
        shuffle=False,
        **loader_kwargs,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = SRSSNet(
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES,
        dim=MODEL_DIM,
        depth=DEPTH,
        dropout=DROPOUT,
    ).to(device)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Model parameters: {parameter_count}")
    print()

    # --------------------------------------------------------
    # Loss / optimizer
    # --------------------------------------------------------

    weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    checkpoint_path = (
        CHECKPOINT_DIR / "srss_cicids_full_best.pt"
    )

    results_path = (
        RESULTS_DIR / "srss_cicids_full_results.json"
    )

    best_f1 = -1.0
    best_epoch = -1
    epochs_without_improvement = 0

    history = []

    print("=" * 80)
    print("STARTING FULL CICIDS2018 TRAINING")
    print("=" * 80)

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        model.train()

        running_loss = 0.0
        running_samples = 0

        all_train_true = []
        all_train_pred = []
        all_train_prob = []

        for X, y in train_loader:

            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(X)

            loss = criterion(logits, y)

            loss.backward()

            optimizer.step()

            batch_size = y.size(0)

            running_loss += loss.item() * batch_size
            running_samples += batch_size

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            all_train_true.append(y.detach().cpu().numpy())
            all_train_pred.append(preds.detach().cpu().numpy())
            all_train_prob.append(probs.detach().cpu().numpy())

        train_true = np.concatenate(all_train_true)
        train_pred = np.concatenate(all_train_pred)
        train_prob = np.concatenate(all_train_prob)

        train_metrics = binary_metrics(
            train_true,
            train_pred,
            train_prob,
        )

        train_loss = running_loss / max(running_samples, 1)

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        epoch_time = time.time() - epoch_start

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": train_metrics["accuracy"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],
            "train_roc_auc": train_metrics["roc_auc"],
            "train_pr_auc": train_metrics["pr_auc"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "time_seconds": epoch_time,
        }

        history.append(row)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_metrics['loss']:.6f} | "
            f"acc={val_metrics['accuracy']:.6f} | "
            f"precision={val_metrics['precision']:.6f} | "
            f"recall={val_metrics['recall']:.6f} | "
            f"F1={val_metrics['f1']:.6f} | "
            f"ROC-AUC={val_metrics['roc_auc']:.6f} | "
            f"PR-AUC={val_metrics['pr_auc']:.6f} | "
            f"time={epoch_time:.1f}s"
        )

        # ----------------------------------------------------
        # Best checkpoint
        # ----------------------------------------------------

        if val_metrics["f1"] > best_f1:

            best_f1 = val_metrics["f1"]
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_f1": best_f1,
                    "config": {
                        "num_features": NUM_FEATURES,
                        "num_classes": NUM_CLASSES,
                        "dim": MODEL_DIM,
                        "depth": DEPTH,
                        "dropout": DROPOUT,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "weight_decay": WEIGHT_DECAY,
                        "seed": SEED,
                    },
                },
                checkpoint_path,
            )

            print(
                f"  -> New best checkpoint: "
                f"F1={best_f1:.6f}"
            )

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print(
                f"Early stopping after "
                f"{PATIENCE} epochs without "
                f"validation F1 improvement."
            )

            break

    # --------------------------------------------------------
    # Restore best model
    # --------------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print()
    print("=" * 80)
    print("BEST VALIDATION CHECKPOINT")
    print("=" * 80)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation F1: {best_f1}")

    # --------------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("FINAL CICIDS2018 TEST EVALUATION")
    print("=" * 80)

    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    for key, value in test_metrics.items():
        print(f"{key}: {value:.6f}")

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results = {
        "dataset": "CICIDS2018",
        "model": "SRSS-Net",
        "best_epoch": best_epoch,
        "best_validation_f1": float(best_f1),
        "test": test_metrics,
        "model_parameters": parameter_count,
        "config": {
            "batch_size": BATCH_SIZE,
            "epochs_max": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "dim": MODEL_DIM,
            "depth": DEPTH,
            "dropout": DROPOUT,
            "patience": PATIENCE,
            "seed": SEED,
            "num_features": NUM_FEATURES,
        },
        "dataset_sizes": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
        },
        "class_counts": {
            "benign": int(class_counts[0]),
            "attack": int(class_counts[1]),
        },
        "history": history,
    }

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print()
    print("Results saved:")
    print(results_path)

    print()
    print("Checkpoint saved:")
    print(checkpoint_path)


if __name__ == "__main__":
    main()
