"""Create independent train/val/test splits of the three processed datasets (same 70/15/15 stratified recipe, different random_state).
Pools the existing train+val+test arrays, undoes the train-fitted standardisation (back to the fixed-log1p feature space), splits again, and
refits a StandardScaler on the NEW TRAIN SPLIT ONLY. Writes data/processed_split<seed>/<dataset>/{X,y}_{train,val,test}.npy and scaler.joblib.
   python -m scripts.resplit --seeds 1 2
Source-file arrays are not needed for the zero-shot experiments and are not written."""
import argparse, numpy as np, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2]); ap.add_argument("--root", default="data/processed"); ap.add_argument("--only", nargs="*", default=None); a = ap.parse_args()
ROOT = Path(a.root); dirs = sorted(p for p in ROOT.iterdir() if p.is_dir() and (p / "X_train.npy").exists() and (a.only is None or p.name in a.only)); print("datasets:", [d.name for d in dirs], flush=True)
def unscale(X, sc, chunk=400000):
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(0, len(X), chunk): out[i:i+chunk] = sc.inverse_transform(np.asarray(X[i:i+chunk], dtype=np.float64)).astype(np.float32)
    return out
for d in dirs:
    sc = joblib.load(d / "scaler.joblib"); parts = []
    for sp in ("train", "val", "test"):
        if (d / f"X_{sp}.npy").exists(): parts.append((unscale(np.load(d / f"X_{sp}.npy", mmap_mode="r"), sc), np.load(d / f"y_{sp}.npy")))
    X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts]); print(d.name, "pooled", X.shape, "attack share %.3f" % y.mean(), flush=True)
    for seed in a.seeds:
        idx = np.arange(len(y)); tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
        va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)
        new = StandardScaler().fit(X[tr]); out = Path(f"data/processed_split{seed}") / d.name; out.mkdir(parents=True, exist_ok=True)
        for nm, ix in (("train", tr), ("val", va), ("test", te)):
            np.save(out / f"X_{nm}.npy", new.transform(X[ix]).astype(np.float32)); np.save(out / f"y_{nm}.npy", y[ix])
        joblib.dump(new, out / "scaler.joblib")
        print(f"  split {seed}: train {len(tr)} val {len(va)} test {len(te)}  train attack share {y[tr].mean():.3f}  test {y[te].mean():.3f}", flush=True)
print("ALL DONE")
