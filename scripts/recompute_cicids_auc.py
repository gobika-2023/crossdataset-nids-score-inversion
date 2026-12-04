import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import torch

from src.models.classifier import SRSSNet


DATA_DIR = PROJECT_ROOT / "data" / "processed" / "cicids"
CKPT = PROJECT_ROOT / "outputs" / "checkpoints" / "srss_cicids_full_best.pt"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
RESULT_PATH = RESULT_DIR / "srss_cicids_full_results.json"

BATCH = 8192


# ============================================================
# Pure-numpy metrics (no sklearn dependency)
# ============================================================

def roc_auc_numpy(y_true, y_score):
    """Mann-Whitney U / rank-based ROC-AUC. Handles ties via average ranks."""
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score).astype(np.float64)

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())

    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]

    # average ranks for ties
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1

    sum_ranks_pos = ranks[y_true == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def average_precision_numpy(y_true, y_score):
    """Average precision = sum over thresholds of (R_n - R_{n-1}) * P_n."""
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score).astype(np.float64)

    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)

    # keep only the last index of each group of equal scores
    distinct = np.where(np.diff(s_sorted))[0]
    idx = np.r_[distinct, len(s_sorted) - 1]

    tp = tp[idx]
    fp = fp[idx]

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos

    prev_recall = np.r_[0.0, recall[:-1]]
    ap = float(((recall - prev_recall) * precision).sum())
    return ap


def threshold_metrics_numpy(y_true, y_pred):
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# ============================================================
# Load data + checkpoint
# ============================================================

X = np.load(DATA_DIR / "X_test.npy", mmap_mode="r")
y = np.load(DATA_DIR / "y_test.npy", mmap_mode="r")

print("X shape:", X.shape)
print("y shape:", y.shape)

labels, counts = np.unique(np.asarray(y), return_counts=True)
print("Test label counts:", dict(zip(labels.tolist(), counts.tolist())))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

checkpoint = torch.load(CKPT, map_location=device, weights_only=False)

model = SRSSNet(
    num_features=checkpoint.get("num_features", 43),
    num_classes=checkpoint.get("num_classes", 2),
    dim=checkpoint.get("model_dim", 64),
    depth=checkpoint.get("depth", 2),
    dropout=checkpoint.get("dropout", 0.0),
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded checkpoint from epoch:", checkpoint.get("best_epoch"))
print("Checkpoint val F1:", checkpoint.get("best_val_f1"))

n_bad_params = sum(
    int((~torch.isfinite(v)).sum())
    for v in checkpoint["model_state_dict"].values()
    if torch.is_floating_point(v)
)
print("Non-finite parameters in checkpoint:", n_bad_params)


# ============================================================
# Inference
# ============================================================

all_prob = []
n_bad_probs = 0

with torch.no_grad():
    for start in range(0, len(y), BATCH):
        xb = np.asarray(X[start:start + BATCH], dtype=np.float32)
        xb = torch.from_numpy(xb).to(device)

        logits = model(xb)
        prob = torch.softmax(logits, dim=1)[:, 1]

        n_bad_probs += int((~torch.isfinite(prob)).sum())
        all_prob.append(prob.cpu().numpy())

y_true = np.asarray(y).astype(np.int64)
y_prob = np.concatenate(all_prob).astype(np.float64)
y_pred = (y_prob >= 0.5).astype(np.int64)

print()
print("Non-finite probabilities:", n_bad_probs, "/", len(y_prob))
print("Probability min/max/mean: %.8f / %.8f / %.8f"
      % (y_prob.min(), y_prob.max(), y_prob.mean()))


# ============================================================
# Metrics — numpy (authoritative) + sklearn (cross-check)
# ============================================================

np_metrics = threshold_metrics_numpy(y_true, y_pred)
np_roc = roc_auc_numpy(y_true, y_prob)
np_ap = average_precision_numpy(y_true, y_prob)

print()
print("=" * 70)
print("NUMPY-COMPUTED TEST METRICS")
print("=" * 70)
print("accuracy : %.6f" % np_metrics["accuracy"])
print("precision: %.6f" % np_metrics["precision"])
print("recall   : %.6f" % np_metrics["recall"])
print("f1       : %.6f" % np_metrics["f1"])
print("roc_auc  : %.6f" % np_roc)
print("pr_auc   : %.6f" % np_ap)
print()
print("Confusion matrix:")
print("  TP=%d  FP=%d" % (np_metrics["tp"], np_metrics["fp"]))
print("  FN=%d  TN=%d" % (np_metrics["fn"], np_metrics["tn"]))

sk_roc = None
sk_ap = None

try:
    from sklearn.metrics import roc_auc_score, average_precision_score
    import sklearn
    print()
    print("sklearn version:", sklearn.__version__)
    print("numpy version:", np.__version__)
    sk_roc = float(roc_auc_score(y_true, y_prob))
    sk_ap = float(average_precision_score(y_true, y_prob))
    print("sklearn roc_auc:", sk_roc)
    print("sklearn pr_auc :", sk_ap)
    print("ROC-AUC agreement (numpy vs sklearn): %.3e" % abs(sk_roc - np_roc))
    print("PR-AUC  agreement (numpy vs sklearn): %.3e" % abs(sk_ap - np_ap))
except ImportError:
    print()
    print("sklearn not importable in this environment — using numpy metrics only.")


# ============================================================
# Patch the saved results JSON
# ============================================================

if RESULT_PATH.exists():
    with open(RESULT_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    results["final_test"]["roc_auc"] = np_roc
    results["final_test"]["pr_auc"] = np_ap
    results["final_test"]["confusion_matrix"] = {
        k: np_metrics[k] for k in ("tp", "fp", "fn", "tn")
    }
    results["auc_recomputed_with"] = "numpy (sklearn unavailable/unreliable in training env)"
    if sk_roc is not None:
        results["auc_sklearn_crosscheck"] = {"roc_auc": sk_roc, "pr_auc": sk_ap}

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print()
    print("Patched results file:", RESULT_PATH)
else:
    print()
    print("Results file not found, nothing patched:", RESULT_PATH)
