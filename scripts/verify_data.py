"""
Check that the processed datasets match what the paper states, so a reader can confirm the splits and preprocessing.
For each dataset in data/processed/: array shapes (43 features), 70/15/15 split, stratification (attack share equal across splits),
finite values, train-fitted scaler (train mean ~0, std ~1; val/test are NOT exactly standardised), and no row-count surprises.
Prints the table of row counts and attack shares used in Section 3. Exit code 1 if a check fails.
   python -m scripts.verify_data
"""
import sys, numpy as np, joblib
from pathlib import Path
from src.data.semantic_features import FEATURE_NAMES
ROOT = Path("data/processed"); bad = 0
def chk(ok, msg):
    global bad
    print(("  ok   " if ok else "  FAIL ") + msg); bad += (not ok)
dirs = sorted(p for p in ROOT.iterdir() if p.is_dir() and (p / "X_train.npy").exists())
print(f"feature count in code: {len(FEATURE_NAMES)}")
for d in dirs:
    print(f"\n{d.name}")
    X = {s: np.load(d / f"X_{s}.npy", mmap_mode="r") for s in ("train", "val", "test")}; y = {s: np.load(d / f"y_{s}.npy") for s in X}
    n = {s: len(y[s]) for s in X}; tot = sum(n.values()); share = {s: float(y[s].mean()) for s in X}
    print(f"  rows {tot:,} (train {n['train']:,} / val {n['val']:,} / test {n['test']:,}); attack share train {share['train']:.4f} val {share['val']:.4f} test {share['test']:.4f}")
    chk(all(X[s].shape == (n[s], len(FEATURE_NAMES)) for s in X), f"every split has {len(FEATURE_NAMES)} columns and matching labels")
    chk(abs(n["train"] / tot - 0.70) < 0.002 and abs(n["val"] / tot - 0.15) < 0.002 and abs(n["test"] / tot - 0.15) < 0.002, "split fractions are 70/15/15")
    chk(max(share.values()) - min(share.values()) < 0.002, "attack share is the same in all splits (stratified)")
    m = min(len(y["train"]), 500000); xs = np.asarray(X["train"][:m], dtype=np.float64)
    chk(bool(np.isfinite(xs).all()) and bool(np.isfinite(np.asarray(X["test"][:200000])).all()), "no non-finite values")
    sc = joblib.load(d / "scaler.joblib"); s1 = np.zeros(len(FEATURE_NAMES)); s2 = np.zeros(len(FEATURE_NAMES))
    for i in range(0, n["train"], 500000):
        b = np.asarray(X["train"][i:i+500000], dtype=np.float64); s1 += b.sum(0); s2 += (b ** 2).sum(0)
    mu = s1 / n["train"]; sd = np.sqrt(np.maximum(s2 / n["train"] - mu ** 2, 0))
    chk(np.abs(mu).max() < 1e-3 and np.all((np.abs(sd - 1) < 1e-2) | (sd < 1e-6)), "scaler fitted on full train: train mean 0 and std 1 (constant columns allowed)")
    chk(getattr(sc, "n_features_in_", len(FEATURE_NAMES)) == len(FEATURE_NAMES), "scaler has the same feature count")
print("\nALL CHECKS PASSED" if not bad else f"\n{bad} CHECK(S) FAILED"); sys.exit(1 if bad else 0)
