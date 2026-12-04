"""
XGBoost in the transfer + few-shot study (closes the 'strongest baseline missing' gap).
Per direction/seed: zero-shot (source XGB on target test), target_only (XGB on k target flows),
joint (XGB on source subset + k target flows, target mapped into source space).
   python -m scripts.run_xgb_transfer --seeds 13 17 23 31 42
Output: outputs/results/xgb_transfer.json
"""
import argparse, json, time, numpy as np, joblib
from pathlib import Path
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--train-rows", type=int, default=200000)
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--ks", type=int, nargs="+", default=[100, 500, 2000, 10000])
ap.add_argument("--directions", nargs="+", default=["unsw>cicids", "cicids>unsw"])
a = ap.parse_args()
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}; LOG1P_IDX = [IDX[n] for n in LOG1P_FEATURES]
NAMES = {"unsw": "unsw_nb15", "cicids": "cicids2018"}

def load(ds):
    d = Path("data/processed") / ds
    return dict(Xtr=np.load(d/"X_train.npy", mmap_mode="r"), ytr=np.load(d/"y_train.npy"),
                Xte=np.load(d/"X_test.npy"), yte=np.load(d/"y_test.npy"), scaler=joblib.load(d/"scaler.joblib"))

def to_source_space(X, tsc, ssc):
    out = []
    for i in range(0, len(X), 100000):
        Xl = tsc.inverse_transform(np.asarray(X[i:i+100000], dtype=np.float64))
        Xl[:, LOG1P_IDX] = np.expm1(Xl[:, LOG1P_IDX]); Xl[:, LOG1P_IDX] = np.log1p(np.maximum(Xl[:, LOG1P_IDX], 0.0))
        out.append(ssc.transform(Xl).astype(np.float32))
    return np.concatenate(out)

def fit(X, y, seed):
    pos = max(int(y.sum()), 1); spw = (len(y) - pos) / pos
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=spw, tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    m.fit(X, y); return m

def metrics(m, X, y):
    p = m.predict_proba(X)[:, 1]
    return dict(auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)))

ROOT = Path("data/processed"); names = {p.name for p in ROOT.iterdir() if p.is_dir()}
def resolve(key):
    for n in names:
        if key in n.lower(): return n
    raise SystemExit(f"no processed dataset dir matching {key}: {names}")
D = {k: load(resolve(k)) for k in ("unsw", "cicids")}
res = []; out = Path("outputs/results/xgb_transfer.json"); out.parent.mkdir(parents=True, exist_ok=True)
for direction in a.directions:
    s, t = direction.split(">"); S, T = D[s], D[t]
    for seed in a.seeds:
        t0 = time.time(); rng = np.random.RandomState(seed)
        si = rng.choice(len(S["ytr"]), min(a.train_rows, len(S["ytr"])), replace=False); si.sort()
        Xs = np.asarray(S["Xtr"][si]); ys = S["ytr"][si]
        Xte_s = to_source_space(T["Xte"], T["scaler"], S["scaler"])
        src = fit(Xs, ys, seed)
        res.append(dict(direction=direction, seed=seed, method="zeroshot", k=0, **metrics(src, Xte_s, T["yte"])))
        perm = rng.permutation(len(T["ytr"]))
        for k in a.ks:
            ki = np.sort(perm[:k]); Xk = np.asarray(T["Xtr"][ki]); yk = T["ytr"][ki]
            if yk.sum() < 2 or (len(yk) - yk.sum()) < 2: continue
            res.append(dict(direction=direction, seed=seed, method="target_only", k=k, **metrics(fit(Xk, yk, seed), T["Xte"], T["yte"])))
            Xk_s = to_source_space(Xk, T["scaler"], S["scaler"])
            res.append(dict(direction=direction, seed=seed, method="joint", k=k,
                            **metrics(fit(np.vstack([Xs, Xk_s]), np.concatenate([ys, yk]), seed), Xte_s, T["yte"])))
        json.dump(res, open(out, "w"), indent=1)
        print(f"{direction} seed {seed} done in {time.time()-t0:.0f}s", flush=True)
