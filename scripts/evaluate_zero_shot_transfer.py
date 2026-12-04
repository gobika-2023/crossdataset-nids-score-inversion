import json
import sys
from pathlib import Path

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier import SRSSNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_FEATURES = 43
MODEL_DIM = 64
DEPTH = 2
DROPOUT = 0.0


DATASETS = {
    "unsw": PROJECT_ROOT / "data" / "processed" / "unsw",
    "cicids": PROJECT_ROOT / "data" / "processed" / "cicids",
}

CHECKPOINTS = {
    "unsw": PROJECT_ROOT / "outputs" / "checkpoints" / "srss_unsw_full_best.pt",
    "cicids": PROJECT_ROOT / "outputs" / "checkpoints" / "srss_cicids_full_best.pt",
}


def load_checkpoint(path):
    print(f"\nLoading checkpoint:")
    print(path)

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False,
    )

    if isinstance(checkpoint, dict):
        print("Checkpoint keys:", list(checkpoint.keys()))

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            # Some checkpoints may contain the state dictionary directly.
            if all(torch.is_tensor(v) for v in checkpoint.values()):
                state_dict = checkpoint
            else:
                raise RuntimeError(
                    f"Could not find model state dictionary in {path}"
                )
    else:
        raise RuntimeError(
            f"Unexpected checkpoint type: {type(checkpoint)}"
        )

    model = SRSSNet(
        num_features=NUM_FEATURES,
        num_classes=2,
        dim=MODEL_DIM,
        depth=DEPTH,
        dropout=DROPOUT,
    ).to(DEVICE)

    model.load_state_dict(state_dict)
    model.eval()

    print("Model loaded successfully.")
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    return model, checkpoint


def load_target_dataset(dataset_name):
    data_dir = DATASETS[dataset_name]

    X = np.load(
        data_dir / "X_test.npy",
        mmap_mode="r",
    )

    y = np.load(
        data_dir / "y_test.npy",
    )

    print(f"\nTarget dataset: {dataset_name}")
    print("X_test:", X.shape, X.dtype)
    print("y_test:", y.shape, y.dtype)

    if X.shape[1] != NUM_FEATURES:
        raise RuntimeError(
            f"{dataset_name}: expected {NUM_FEATURES} features, "
            f"got {X.shape[1]}"
        )

    if not np.isfinite(X).all():
        raise RuntimeError(
            f"{dataset_name}: non-finite values detected"
        )

    return X, y


@torch.no_grad()
def evaluate(model, X, y, batch_size=8192):
    logits_list = []

    for start in range(0, len(y), batch_size):
        end = min(start + batch_size, len(y))

        xb = torch.from_numpy(
            np.asarray(X[start:end], dtype=np.float32)
        ).to(DEVICE)

        logits = model(xb)

        logits_list.append(
            logits.detach().cpu()
        )

    logits = torch.cat(logits_list, dim=0)

    probabilities = torch.softmax(logits, dim=1)[:, 1].numpy()

    predictions = (probabilities >= 0.5).astype(np.int64)

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(
        y,
        predictions,
        zero_division=0,
    )
    recall = recall_score(
        y,
        predictions,
        zero_division=0,
    )
    f1 = f1_score(
        y,
        predictions,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y,
        probabilities,
    )

    pr_auc = average_precision_score(
        y,
        probabilities,
    )

    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y)),
        "attack_count": int(np.sum(y == 1)),
        "benign_count": int(np.sum(y == 0)),
    }


def main():

    print("=" * 80)
    print("SRSS-NET ZERO-SHOT CROSS-DATASET EVALUATION")
    print("=" * 80)

    print("Device:", DEVICE)

    for source in ["unsw", "cicids"]:

        target = "cicids" if source == "unsw" else "unsw"

        print()
        print("=" * 80)
        print(f"SOURCE: {source.upper()} -> TARGET: {target.upper()}")
        print("=" * 80)

        checkpoint_path = CHECKPOINTS[source]

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        model, checkpoint = load_checkpoint(
            checkpoint_path
        )

        X_target, y_target = load_target_dataset(
            target
        )

        metrics = evaluate(
            model,
            X_target,
            y_target,
        )

        print()
        print("ZERO-SHOT RESULTS")
        print("-" * 80)

        for key in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
        ]:
            print(
                f"{key:12s}: {metrics[key]:.6f}"
            )

        print()
        print("CONFUSION MATRIX")
        print("-" * 80)
        print(
            f"TN={metrics['tn']:,} "
            f"FP={metrics['fp']:,} "
            f"FN={metrics['fn']:,} "
            f"TP={metrics['tp']:,}"
        )

        print()
        print(
            f"Target samples: {metrics['n']:,} "
            f"(benign={metrics['benign_count']:,}, "
            f"attack={metrics['attack_count']:,})"
        )

        output_dir = (
            PROJECT_ROOT
            / "outputs"
            / "transfer"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_dir
            / f"srss_{source}_to_{target}_zero_shot.json"
        )

        result = {
            "experiment": "zero_shot_cross_dataset",
            "source_dataset": source,
            "target_dataset": target,
            "checkpoint": str(checkpoint_path),
            "model": "SRSS-Net",
            "representation": "shared43-v2",
            "num_features": NUM_FEATURES,
            "model_dim": MODEL_DIM,
            "depth": DEPTH,
            "dropout": DROPOUT,
            "device": str(DEVICE),
            "evaluation": metrics,
        }

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                result,
                f,
                indent=2,
            )

        print()
        print("Saved:")
        print(output_path)


if __name__ == "__main__":
    main()
