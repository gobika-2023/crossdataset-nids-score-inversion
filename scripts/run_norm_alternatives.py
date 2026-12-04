"""
Zero-shot single-source transfer under four LABEL-FREE normalisations (6 directions x 5 seeds x XGBoost+MLP):
  source  target mapped through the SOURCE scaler (the usual protocol)
  domain  each dataset standardised with its OWN train statistics (stored X)
  coral   domain, then target features re-coloured to the source covariance (CORAL; uses unlabeled target train rows)
  rank    each dataset rank-transformed to a normal with its OWN quantiles (per-domain QuantileTransformer)
   python -m scripts.run_norm_alternatives --seeds 13 17 23 31 42
Resume-safe. Output: outputs/results/norm_alternatives.json
"""
import argparse, json, math, time, itertools, numpy as np, joblib, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from scipy.linalg import sqrtm
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import QuantileTransformer
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42]); ap.add_argument("--train-rows", type=int, default=150000)
ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--variants", nargs="+", default=["source", "domain", "coral", "rank"])
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev, flush=True)
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}; LOG1P_IDX = [IDX[n] for n in LOG1P_FEATURES]
ROOT = Path("data/processed"); dirs = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and (p / "X_train.npy").exists())
def pick(pred):
    c = [d for d in dirs if pred(d.lower())]
    if len(c) != 1: raise SystemExit(f"cannot identify dataset folder among {dirs}: {c}")
    return c[0]
NAME = {"unsw": pick(lambda d: "unsw" in d), "cic18": pick(lambda d: "2018" in d or ("cicids" in d and "2017" not in d)), "cic17": pick(lambda d: "2017" in d)}
D = {}
for n, f in NAME.items():
    d = ROOT / f
    D[n] = dict(Xtr=np.load(d/"X_train.npy", mmap_mode="r"), ytr=np.load(d/"y_train.npy"), Xte=np.load(d/"X_test.npy"), yte=np.load(d/"y_test.npy"), sc=joblib.load(d/"scaler.joblib"))

def to_source(X, tsc, ssc):
    Xl = tsc.inverse_transform(np.asarray(X, dtype=np.float64))
    Xl[:, LOG1P_IDX] = np.expm1(Xl[:, LOG1P_IDX]); Xl[:, LOG1P_IDX] = np.log1p(np.maximum(Xl[:, LOG1P_IDX], 0.0))
    return ssc.transform(Xl).astype(np.float32)
def msqrt(C, inv=False):
    w, V = np.linalg.eigh(C); w = np.clip(w, 1e-6, None); return (V * (w ** (-0.5 if inv else 0.5))) @ V.T

def mlp_prob(Xtr, ytr, Xte, seed):
    torch.manual_seed(seed); h = 272
    m = nn.Sequential(nn.Linear(43, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2)).to(dev)
    X = torch.from_numpy(Xtr.astype(np.float32)).to(dev); y = torch.from_numpy(ytr).long().to(dev)
    cnt = torch.bincount(y, minlength=2).float().clamp(min=1); lossf = nn.CrossEntropyLoss(weight=(len(y) / (2.0 * cnt)).to(dev))
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); bs = 1024
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * math.ceil(len(y) / bs), pct_start=0.1)
    for _ in range(a.epochs):
        m.train(); perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), bs):
            j = perm[i:i+bs]; opt.zero_grad(); lossf(m(X[j]), y[j]).backward(); opt.step(); sch.step()
    m.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(Xte), 16384):
            o.append(torch.softmax(m(torch.from_numpy(Xte[i:i+16384].astype(np.float32)).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)
def xgb_prob(Xtr, ytr, Xte, seed):
    pos = max(int(ytr.sum()), 1)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=(len(ytr) - pos) / pos, tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]

out = Path("outputs/results/norm_alternatives.json"); out.parent.mkdir(parents=True, exist_ok=True)
res = json.load(open(out)) if out.exists() else []; done = {(r["direction"], r["seed"]) for r in res}
for s, t in itertools.permutations(NAME, 2):
    S, T = D[s], D[t]; direction = f"{s}>{t}"
    for seed in a.seeds:
        if (direction, seed) in done: continue
        t0 = time.time(); rng = np.random.RandomState(seed)
        i = np.sort(rng.choice(len(S["ytr"]), min(a.train_rows, len(S["ytr"])), replace=False)); Xs, ys = np.asarray(S["Xtr"][i]), S["ytr"][i]
        j = np.sort(rng.choice(len(T["ytr"]), min(a.train_rows, len(T["ytr"])), replace=False)); Xt_unl = np.asarray(T["Xtr"][j])   # unlabeled target train rows
        Xte = np.asarray(T["Xte"]); yte = T["yte"]; rows = []
        for var in a.variants:
            if var == "source": tr, te = Xs, to_source(Xte, T["sc"], S["sc"])
            elif var == "domain": tr, te = Xs, Xte
            elif var == "coral":
                Cs = np.cov(Xs, rowvar=False) + 1e-3 * np.eye(43); Ct = np.cov(Xt_unl, rowvar=False) + 1e-3 * np.eye(43)
                A = np.real(msqrt(Ct, inv=True) @ msqrt(Cs)); tr, te = Xs, (Xte @ A).astype(np.float32)
            else:
                qs = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xs)
                qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xt_unl)
                tr, te = qs.transform(Xs).astype(np.float32), qt.transform(Xte).astype(np.float32)
            for mname, fn in (("xgb", xgb_prob), ("mlp", mlp_prob)):
                p = fn(tr, ys, te, seed); rows.append(dict(variant=var, model=mname, auc=float(roc_auc_score(yte, p)), pr_auc=float(average_precision_score(yte, p))))
        res += [dict(direction=direction, seed=seed, **r) for r in rows]; json.dump(res, open(out, "w"), indent=1)
        print(f"{direction} seed {seed} done in {time.time()-t0:.0f}s: " + ", ".join(f"{r['variant']}/{r['model']}={r['auc']:.3f}" for r in rows), flush=True)
print("ALL DONE", flush=True)
