"""
Write outputs/results/manifest.json: everything needed to re-run and compare. Python and package versions, CUDA/torch device, git commit if any,
seeds, feature names and the log1p feature list, split rule, hashes of the scripts and of the labels/scalers/result files, and row counts per dataset.
Add --hash-arrays to also hash the large X_*.npy files (slow, several minutes).
   python -m scripts.make_manifest [--hash-arrays]
"""
import sys, json, hashlib, platform, subprocess, importlib, numpy as np, joblib
from pathlib import Path
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES, RANDOM_STATE, TRAIN_SIZE, VAL_SIZE, TEST_SIZE
def sha(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk): h.update(b)
    return h.hexdigest()
def ver(m):
    try: return importlib.import_module(m).__version__
    except Exception: return None
man = dict(python=sys.version, platform=platform.platform(), packages={m: ver(m) for m in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "torch", "joblib", "matplotlib")},
           seeds=[13, 17, 23, 31, 42], split=dict(train=TRAIN_SIZE, val=VAL_SIZE, test=TEST_SIZE, random_state=RANDOM_STATE, stratified=True),
           n_features=len(FEATURE_NAMES), feature_names=list(FEATURE_NAMES), log1p_features=list(LOG1P_FEATURES))
try:
    import torch; man["torch_cuda"] = torch.version.cuda; man["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
except Exception: pass
try: man["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
except Exception: man["git_commit"] = None
man["scripts"] = {p.name: sha(p) for p in sorted(Path("scripts").glob("*.py")) + sorted(Path("src/data").glob("*.py"))}
data = {}
for d in sorted(p for p in Path("data/processed").iterdir() if p.is_dir() and (p / "y_train.npy").exists()):
    e = {s: dict(rows=int(len(np.load(d / f"y_{s}.npy"))), y_sha256=sha(d / f"y_{s}.npy")) for s in ("train", "val", "test")}
    sc = joblib.load(d / "scaler.joblib"); e["scaler_mean_head"] = [float(v) for v in np.asarray(getattr(sc, "mean_", []))[:5]]
    if "--hash-arrays" in sys.argv: e["X_sha256"] = {s: sha(d / f"X_{s}.npy") for s in ("train", "val", "test")}
    data[d.name] = e
man["data"] = data; man["results"] = {p.name: sha(p) for p in sorted(Path("outputs/results").glob("*.json"))}
Path("outputs/results").mkdir(parents=True, exist_ok=True); json.dump(man, open("outputs/results/manifest.json", "w"), indent=1); print("wrote outputs/results/manifest.json")
