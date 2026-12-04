import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import random
import json
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from src.models.classifier import SRSSNet


# ============================================================
# Configuration
# ============================================================

SEED = 42

BATCH_SIZE = 4096
EPOCHS = 30

LR = 1e-3
WEIGHT_DECAY = 1e-4

MODEL_DIM = 64
DEPTH = 2
DROPOUT = 0.0

PATIENCE = 5

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw"
OUT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"

OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# Memmap dataset
# ============================================================

class MemmapDataset(Dataset):

    def __init__(self, x_path, y_path):
        self.X = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")

        assert len(self.X) == len(self.y)
        assert self.X.shape[1] == 43

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):

        x = np.array(
            self.X[idx],
            dtype=np.float32,
            copy=True,
        )

        y = np.int64(self.y[idx])

        return torch.from_numpy(x), torch.tensor(y)


# ============================================================
# Load data
# ============================================================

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

print()
print("Dataset sizes:")
print("Train:", len(train_ds))
print("Val:  ", len(val_ds))
print("Test: ", len(test_ds))


# ============================================================
# Data loaders
# ============================================================

loader_kwargs = {
    "batch_size": BATCH_SIZE,
    "num_workers": 0,
    "pin_memory": torch.cuda.is_available(),
}

class FastLoader:
    """Whole split in RAM as tensors; batches by slicing (no per-sample Python calls)."""
    def __init__(self, ds, batch_size, shuffle):
        self.dataset = ds
        self.X = torch.from_numpy(np.ascontiguousarray(ds.X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(ds.y)).long()
        self.bs, self.shuffle = batch_size, shuffle
    def __len__(self):
        return (len(self.y) + self.bs - 1) // self.bs
    def __iter__(self):
        idx = torch.randperm(len(self.y)) if self.shuffle else torch.arange(len(self.y))
        for i in range(0, len(idx), self.bs):
            j = idx[i:i + self.bs]
            yield self.X[j], self.y[j]

train_loader = FastLoader(train_ds, BATCH_SIZE, True)
val_loader = FastLoader(val_ds, BATCH_SIZE, False)
test_loader = FastLoader(test_ds, BATCH_SIZE, False)


# ============================================================
# Class distribution
# ============================================================

train_y = np.load(
    DATA_DIR / "y_train.npy",
    mmap_mode="r",
)

counts = np.bincount(
    np.asarray(train_y),
    minlength=2,
).astype(np.float64)

print()
print("Training classes:")
print("Benign:", int(counts[0]))
print("Attack:", int(counts[1]))

class_weights = counts.sum() / (2.0 * counts)

print("Class weights:", class_weights)


# ============================================================
# Model
# ============================================================

model = SRSSNet(
    num_features=43,
    num_classes=2,
    dim=MODEL_DIM,
    depth=DEPTH,
    dropout=DROPOUT,
).to(device)

num_params = sum(
    p.numel()
    for p in model.parameters()
)

print()
print("Model parameters:", num_params)


# ============================================================
# Loss / optimizer
# ============================================================

weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device,
)

criterion = torch.nn.CrossEntropyLoss(
    weight=weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)


# ============================================================
# Evaluation function
# ============================================================

def evaluate(loader):

    model.eval()

    loss_sum = 0.0
    n_total = 0

    all_y = []
    all_pred = []
    all_prob = []

    with torch.no_grad():

        for xb, yb in loader:

            xb = xb.to(
                device,
                non_blocking=True,
            )

            yb = yb.to(
                device,
                non_blocking=True,
            )

            logits = model(xb)

            loss = criterion(
                logits,
                yb,
            )

            prob = torch.softmax(
                logits,
                dim=1,
            )[:, 1]

            pred = (
                prob >= 0.5
            ).long()

            loss_sum += (
                loss.item() * len(yb)
            )

            n_total += len(yb)

            all_y.append(
                yb.cpu().numpy()
            )

            all_pred.append(
                pred.cpu().numpy()
            )

            all_prob.append(
                prob.cpu().numpy()
            )

    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)

    loss_value = loss_sum / n_total

    metrics = {
        "loss": float(loss_value),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                y_prob,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                y_prob,
            )
        ),
    }

    return metrics


# ============================================================
# Training
# ============================================================

best_f1 = -1.0
best_epoch = -1
best_state = None

epochs_without_improvement = 0

history = []

print()
print("=" * 80)
print("STARTING FULL UNSW TRAINING")
print("=" * 80)

start_time = time.time()

for epoch in range(1, EPOCHS + 1):

    model.train()

    train_loss_sum = 0.0
    train_n = 0

    epoch_start = time.time()

    for xb, yb in train_loader:

        xb = xb.to(
            device,
            non_blocking=True,
        )

        yb = yb.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(xb)

        loss = criterion(
            logits,
            yb,
        )

        loss.backward()

        optimizer.step()

        train_loss_sum += (
            loss.item() * len(yb)
        )

        train_n += len(yb)

    train_loss = (
        train_loss_sum / train_n
    )

    val_metrics = evaluate(
        val_loader
    )

    elapsed = (
        time.time() - epoch_start
    )

    record = {
        "epoch": epoch,
        "train_loss": float(train_loss),
        "epoch_seconds": float(elapsed),
        **{
            f"val_{k}": v
            for k, v in val_metrics.items()
        },
    }

    history.append(record)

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
        f"time={elapsed:.1f}s"
    )

    # --------------------------------------------------------
    # Best checkpoint based ONLY on validation F1
    # --------------------------------------------------------

    if val_metrics["f1"] > best_f1:

        best_f1 = val_metrics["f1"]
        best_epoch = epoch

        best_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

        epochs_without_improvement = 0

        checkpoint_path = (
            OUT_DIR / "srss_unsw_full_best.pt"
        )

        torch.save(
            {
                "model_state_dict": best_state,
                "best_epoch": best_epoch,
                "best_val_f1": best_f1,
                "seed": SEED,
                "model_dim": MODEL_DIM,
                "depth": DEPTH,
                "dropout": DROPOUT,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "num_features": 43,
                "num_classes": 2,
            },
            checkpoint_path,
        )

        print(
            f"  -> New best checkpoint: "
            f"F1={best_f1:.6f}"
        )

    else:

        epochs_without_improvement += 1

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    if epochs_without_improvement >= PATIENCE:

        print(
            f"Early stopping after "
            f"{PATIENCE} epochs without "
            f"validation F1 improvement."
        )

        break


total_time = time.time() - start_time


# ============================================================
# Restore best validation checkpoint
# ============================================================

print()
print("=" * 80)
print("BEST VALIDATION CHECKPOINT")
print("=" * 80)

print("Best epoch:", best_epoch)
print("Best validation F1:", best_f1)

model.load_state_dict(best_state)
model.to(device)


# ============================================================
# Final TEST evaluation
#
# IMPORTANT:
# Test is evaluated ONLY ONCE after model selection.
# ============================================================

print()
print("=" * 80)
print("FINAL UNSW TEST EVALUATION")
print("=" * 80)

test_metrics = evaluate(
    test_loader
)

for key, value in test_metrics.items():

    print(
        f"{key}: {value:.6f}"
    )


# ============================================================
# Save results
# ============================================================

results = {
    "dataset": "UNSW-NB15",
    "representation": "shared43-v2",
    "seed": SEED,
    "model": "SRSS-Net",
    "num_features": 43,
    "model_dim": MODEL_DIM,
    "depth": DEPTH,
    "dropout": DROPOUT,
    "batch_size": BATCH_SIZE,
    "epochs_requested": EPOCHS,
    "best_epoch": best_epoch,
    "best_val_f1": best_f1,
    "total_training_seconds": total_time,
    "num_parameters": num_params,
    "train_size": len(train_ds),
    "val_size": len(val_ds),
    "test_size": len(test_ds),
    "history": history,
    "final_test": test_metrics,
}

result_path = (
    RESULT_DIR / "srss_unsw_full_results.json"
)

with open(
    result_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        results,
        f,
        indent=2,
    )


print()
print("Results saved:")
print(result_path)

print()
print("Checkpoint saved:")
print(
    OUT_DIR /
    "srss_unsw_full_best.pt"
)
