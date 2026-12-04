"""
Three-dataset transfer + few-shot study (UNSW-NB15, CSE-CIC-IDS2018, CIC-IDS-2017): all 6 directions, MLP and XGBoost.
For every direction src>tgt and seed:
  zeroshot     model trained on source (200k rows), target test mapped into source space, no target labels
  target_only  model trained only on k labelled target flows (target space)
  joint        model trained on source subset + k target flows (target mapped into source space)
Also writes per-feature univariate AUC sign agreement for all dataset pairs (the 'why transfer fails' analysis).
   python -m scripts.run_three_dataset --seeds 13 17 23 31 42
Resume-safe: re-run the same command and finished (direction, seed) pairs are skipped.
Output: outputs/results/three_dataset_<norm>.json (default norm=domain)
"""
import argparse, json, math, time, itertools, numpy as np, joblib, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--train-rows", type=int, default=200000)
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--ks", type=int, nargs="+", default=[100, 500, 2000, 10000])
ap.add_argument("--src-epochs", type=int, default=15)
ap.add_argument("--norm", choices=["source", "domain"], default="domain",
                help="source: map target into the source scaler (old protocol). domain: every dataset keeps its OWN train-fitted standardisation (label-free, needs only unlabeled target stats)")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev, flush=True)
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}; LOG1P_IDX = [IDX[n] for n in LOG1P_FEATURES]
ROOT = Path("data/processed"); dirs = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and (p / "X_train.npy").exists())
def pick(pred):
    c = [d for d in dirs if pred(d.lower())]
    if len(c) != 1: raise SystemExit(f"cannot uniquely identify dataset folder among {dirs}: matches {c}")
    return c[0]
NAME = {"unsw": pick(lambda d: "unsw" in d), "cic18": pick(lambda d: "2018" in d or ("cicids" in d and "2017" not in d)),
        "cic17": pick(lambda d: "2017" in d)}
print("datasets:", NAME, flush=True)

def load(n):
    d = ROOT / NAME[n]
    return dict(Xtr=np.load(d/"X_train.npy", mmap_mode="r"), ytr=np.load(d/"y_train.npy"), Xte=np.load(d/"X_test.npy"),
                yte=np.load(d/"y_test.npy"), scaler=joblib.load(d/"scaler.joblib"))
D = {n: load(n) for n in NAME}

def to_source_space(X, tsc, ssc):
    if a.norm == "domain": return np.asarray(X, dtype=np.float32)
    out = []
    for i in range(0, len(X), 100000):
        Xl = tsc.inverse_transform(np.asarray(X[i:i+100000], dtype=np.float64))
        Xl[:, LOG1P_IDX] = np.expm1(Xl[:, LOG1P_IDX]); Xl[:, LOG1P_IDX] = np.log1p(np.maximum(Xl[:, LOG1P_IDX], 0.0))
        out.append(ssc.transform(Xl).astype(np.float32))
    return np.concatenate(out)

# ---------- models ----------
def mlp_fit(X, y, seed, epochs, batch, lr=1e-3):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(43, 272), nn.GELU(), nn.Linear(272, 272), nn.GELU(), nn.Linear(272, 2)).to(dev)
    X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(dev); y = torch.from_numpy(np.asarray(y)).long().to(dev)
    cnt = torch.bincount(y, minlength=2).float().clamp(min=1); w = (len(y) / (2.0 * cnt)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4); lossf = nn.CrossEntropyLoss(weight=w)
    steps = epochs * math.ceil(len(y) / batch); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), batch):
            j = perm[i:i+batch]; opt.zero_grad(); lossf(m(X[j]), y[j]).backward(); opt.step(); sch.step()
    return m
@torch.no_grad()
def mlp_prob(m, X):
    m.eval(); o = []
    for i in range(0, len(X), 16384):
        o.append(torch.softmax(m(torch.from_numpy(np.ascontiguousarray(X[i:i+16384], dtype=np.float32)).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)
def xgb_fit(X, y, seed):
    pos = max(int(y.sum()), 1)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=(len(y) - pos) / pos, tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    m.fit(X, y); return m
def score(p, y): return dict(auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)))
def fit_pred(kind, X, y, seed, Xte, epochs, batch):
    if kind == "mlp": return mlp_prob(mlp_fit(X, y, seed, epochs, batch), Xte)
    return xgb_fit(X, y, seed).predict_proba(Xte)[:, 1]

# ---------- feature sign analysis (univariate AUC per feature, 100k train rows each) ----------
out_dir = Path("outputs/results"); out_dir.mkdir(parents=True, exist_ok=True)
auc_f = {}
for n, d in D.items():
    rng = np.random.RandomState(0); i = np.sort(rng.choice(len(d["ytr"]), min(100000, len(d["ytr"])), replace=False))
    X = np.asarray(d["Xtr"][i]); y = d["ytr"][i]
    auc_f[n] = np.array([roc_auc_score(y, X[:, j]) if X[:, j].std() > 0 else 0.5 for j in range(43)])
signs = {}
for p, q in itertools.combinations(auc_f, 2):
    sp = spearmanr(auc_f[p] - 0.5, auc_f[q] - 0.5)[0]
    strong = (np.abs(auc_f[p] - 0.5) > 0.05) & (np.abs(auc_f[q] - 0.5) > 0.05)
    flip = [FEATURE_NAMES[j] for j in np.where(strong & (np.sign(auc_f[p] - 0.5) != np.sign(auc_f[q] - 0.5)))[0]]
    signs[f"{p}~{q}"] = dict(spearman=float(sp), n_strong_both=int(strong.sum()), n_flip=len(flip), flip_features=flip)
    print(f"sign analysis {p}~{q}: Spearman {sp:+.2f}, strong-in-both {int(strong.sum())}, flips {len(flip)}: {flip}", flush=True)
json.dump(dict(auc_per_feature={n: v.tolist() for n, v in auc_f.items()}, pairs=signs), open(out_dir / f"three_dataset_signs_{a.norm}.json", "w"), indent=1)

# ---------- main study ----------
path = out_dir / f"three_dataset_{a.norm}.json"; res = json.load(open(path)) if path.exists() else []
done = {(r["direction"], r["seed"]) for r in res}
for s, t in itertools.permutations(NAME, 2):
    direction = f"{s}>{t}"; S, T = D[s], D[t]
    for seed in a.seeds:
        if (direction, seed) in done: continue
        t0 = time.time(); rng = np.random.RandomState(seed)
        si = np.sort(rng.choice(len(S["ytr"]), min(a.train_rows, len(S["ytr"])), replace=False))
        Xs, ys = np.asarray(S["Xtr"][si]), S["ytr"][si]
        Xte_s = to_source_space(T["Xte"], T["scaler"], S["scaler"]); rows = []
        for kind in ("mlp", "xgb"):
            rows.append(dict(model=kind, method="zeroshot", k=0, **score(fit_pred(kind, Xs, ys, seed, Xte_s, a.src_epochs, 1024), T["yte"])))
        perm = rng.permutation(len(T["ytr"]))
        for k in a.ks:
            ki = np.sort(perm[:k]); Xk, yk = np.asarray(T["Xtr"][ki]), T["ytr"][ki]
            if yk.sum() < 2 or (len(yk) - yk.sum()) < 2: continue
            Xk_s = to_source_space(Xk, T["scaler"], S["scaler"]); batch = min(256, k)
            ep = max(20, math.ceil(400 / math.ceil(k / batch)))
            for kind in ("mlp", "xgb"):
                rows.append(dict(model=kind, method="target_only", k=k, **score(fit_pred(kind, Xk, yk, seed, T["Xte"], ep, batch), T["yte"])))
                rows.append(dict(model=kind, method="joint", k=k, **score(fit_pred(kind, np.vstack([Xs, Xk_s]), np.concatenate([ys, yk]), seed, Xte_s, a.src_epochs, 1024), T["yte"])))
        res += [dict(direction=direction, seed=seed, **r) for r in rows]; json.dump(res, open(path, "w"), indent=1)
        print(f"{direction} seed {seed} done in {time.time()-t0:.0f}s", flush=True)
print("ALL DONE", flush=True)
