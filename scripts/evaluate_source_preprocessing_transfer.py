import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from src.models.classifier import SRSSNet
from src.data.semantic_features import FEATURE_NAMES


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_FEATURES = 43
MODEL_DIM = 64
DEPTH = 2
DROPOUT = 0.0
BATCH_SIZE = 8192

from src.data.prepare_datasets import LOG1P_FEATURES

assert len(LOG1P_FEATURES) == 28

FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
LOG1P_INDICES = [FEATURE_INDEX[name] for name in LOG1P_FEATURES]


def recover_semantic_features(X_scaled, target_scaler):
    """
    Recover the semantic representation before StandardScaler.

    Process originally used:
        semantic -> log1p(28 features) -> StandardScaler

    Therefore:
        X_scaled
          -> inverse StandardScaler
          -> expm1 on 28 log1p features
          -> semantic representation
    """
    X_log = target_scaler.inverse_transform(X_scaled)

    X_semantic = X_log.copy()

    # Reverse fixed log1p.
    X_semantic[:, LOG1P_INDICES] = np.expm1(
        X_log[:, LOG1P_INDICES]
    )

    return X_semantic.astype(np.float32, copy=False)


def apply_source_preprocessing(X_semantic, source_scaler):
    """
    Apply the source-domain preprocessing:
        semantic -> log1p(28 features) -> source StandardScaler
    """
    X_log = X_semantic.copy()

    X_log[:, LOG1P_INDICES] = np.log1p(
        np.maximum(X_log[:, LOG1P_INDICES], 0.0)
    )

    return source_scaler.transform(X_log).astype(
        np.float32,
        copy=False,
    )


def evaluate(model, X, y):
    model.eval()

    probs = []

    with torch.no_grad():
        for start in range(0, len(X), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(X))

            xb = torch.from_numpy(
                np.ascontiguousarray(X[start:end])
            ).to(DEVICE)

            logits = model(xb)
            p = torch.softmax(logits, dim=1)[:, 1]

            probs.append(p.cpu().numpy())

    prob = np.concatenate(probs)
    pred = (prob >= 0.5).astype(np.int64)

    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y, prob)
        ),
        "pr_auc": float(
            average_precision_score(y, prob)
        ),
    }

    cm = confusion_matrix(y, pred)

    return metrics, cm


def load_model(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    model = SRSSNet(
        num_features=NUM_FEATURES,
        num_classes=2,
        dim=MODEL_DIM,
        depth=DEPTH,
        dropout=DROPOUT,
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def run_transfer(
    source_name,
    target_name,
    source_checkpoint,
):
    print("=" * 80)
    print(f"SOURCE: {source_name.upper()} -> TARGET: {target_name.upper()}")
    print("=" * 80)

    source_dir = Path("data/processed") / source_name
    target_dir = Path("data/processed") / target_name

    print(f"Loading source checkpoint:")
    print(source_checkpoint)

    model = load_model(source_checkpoint)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    print()
    print("Loading target processed test data...")

    X_target = np.load(
        target_dir / "X_test.npy",
        mmap_mode="r",
    )

    y_target = np.load(
        target_dir / "y_test.npy",
    )

    print("Target X:", X_target.shape)
    print("Target y:", y_target.shape)

    print()
    print("Loading source and target scalers...")

    source_scaler = joblib.load(
        source_dir / "scaler.joblib"
    )

    target_scaler = joblib.load(
        target_dir / "scaler.joblib"
    )

    print("Source scaler:", type(source_scaler).__name__)
    print("Target scaler:", type(target_scaler).__name__)

    print()
    print("Recovering target semantic representation...")

    # Work in chunks to avoid unnecessary RAM pressure.
    transformed_batches = []

    for start in range(0, len(X_target), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X_target))

        X_chunk = np.asarray(
            X_target[start:end],
            dtype=np.float32,
        )

        X_semantic = recover_semantic_features(
            X_chunk,
            target_scaler,
        )

        X_source_scaled = apply_source_preprocessing(
            X_semantic,
            source_scaler,
        )

        transformed_batches.append(X_source_scaled)

    X_transfer = np.concatenate(
        transformed_batches,
        axis=0,
    )

    print("Source-preprocessed target shape:", X_transfer.shape)

    print()
    print("Running source model on target domain...")

    metrics, cm = evaluate(
        model,
        X_transfer,
        y_target,
    )

    print()
    print("SOURCE-PREPROCESSING TRANSFER RESULTS")
    print("-" * 80)

    for key, value in metrics.items():
        print(f"{key:12s}: {value:.6f}")

    print()
    print("CONFUSION MATRIX")
    print("-" * 80)

    tn, fp, fn, tp = cm.ravel()

    print(f"TN={tn:,} FP={fp:,}")
    print(f"FN={fn:,} TP={tp:,}")

    print()
    print(
        f"Target samples: {len(y_target):,} "
        f"(benign={(y_target == 0).sum():,}, "
        f"attack={(y_target == 1).sum():,})"
    )

    output_dir = Path("outputs/transfer")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir
        / f"srss_{source_name}_to_{target_name}_"
          "source_preprocessing_transfer.json"
    )

    result = {
        "source_dataset": source_name,
        "target_dataset": target_name,
        "protocol": (
            "Recover target semantic representation from "
            "target-standardized X_test using target scaler, "
            "then apply source log1p + source StandardScaler "
            "before source-model inference."
        ),
        "model_parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "metrics": metrics,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "target_samples": int(len(y_target)),
        "target_benign": int((y_target == 0).sum()),
        "target_attack": int((y_target == 1).sum()),
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print()
    print("Saved:")
    print(output_path)


def main():
    print("=" * 80)
    print("SRSS-NET SOURCE-PREPROCESSING CROSS-DATASET TRANSFER")
    print("=" * 80)
    print("Device:", DEVICE)
    print()

    run_transfer(
        "unsw",
        "cicids",
        "outputs/checkpoints/srss_unsw_full_best.pt",
    )

    print()
    print()

    run_transfer(
        "cicids",
        "unsw",
        "outputs/checkpoints/srss_cicids_full_best.pt",
    )


if __name__ == "__main__":
    main()
