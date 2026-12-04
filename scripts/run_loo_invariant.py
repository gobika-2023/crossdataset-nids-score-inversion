"""
Leave-one-dataset-out (2 sources -> 1 unseen target), NO target labels used anywhere.
Variants (feature set x normalisation):
  A  pooled sources, one common scaler (fit on pooled source train, applied to every dataset in log space), all 43 features
  B  pooled sources, each dataset standardised with its OWN train statistics (stored X), all 43 features
  C  = A restricted to sign-consistent features
  D  = B restricted to sign-consistent features
Sign-consistent feature: per-feature attack-vs-benign AUC computed on each SOURCE train split separately; kept if
|AUC-0.5| > thr in both sources and the sign agrees. Computed on source labels only.
   python -m scripts.run_loo_invariant --seeds 13 17 23 31 42
Output: outputs/results/loo_invariant.json
"""
import argparse, json, math, time, numpy as np, joblib, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from src.data.semantic_features import FEATURE_NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--rows-per-source", type=int, default=150000)
ap.add_argument("--thr", type=float, default=0.05); ap.add_argument("--epochs", type=int, default=15)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev, flush=True)
ROOT = Path("data/processed"); dirs = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and (p / "X_train.npy").exists())
def pick(pred):
    c = [d for d in dirs if pred(d.lower())]
    if len(c) != 1: raise SystemExit(f"cannot identify dataset folder among {dirs}: {c}")
    return c[0]
NAME = {"unsw": pick(lambda d: "unsw" in d), "cic18": pick(lambda d: "2018" in d or ("cicids" in d and "2017" not in d)), "cic17": pick(lambda d: "2017" in d)}
print("datasets:", NAME, flush=True)
D = {}
for n, f in NAME.items():
    d = ROOT / f
    D[n] = dict(Xtr=np.load(d/"X_train.npy", mmap_mode="r"), ytr=np.load(d/"y_train.npy"), Xte=np.load(d/"X_test.npy"),
                yte=np.load(d/"y_test.npy"), sc=joblib.load(d/"scaler.joblib"))
to_log = lambda n, X: D[n]["sc"].inverse_transform(np.asarray(X, dtype=np.float64))   # back to (log1p-)space

def mlp_prob(Xtr, ytr, Xte, seed):
    torch.manual_seed(seed); h = 272
    m = nn.Sequential(nn.Linear(Xtr.shape[1], h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2)).to(dev)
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

out = Path("outputs/results/loo_invariant.json"); out.parent.mkdir(parents=True, exist_ok=True)
res = json.load(open(out)) if out.exists() else []; done = {(r["target"], r["seed"]) for r in res}
for tgt in NAME:
    srcs = [n for n in NAME if n != tgt]
    for seed in a.seeds:
        if (tgt, seed) in done: continue
        t0 = time.time(); rng = np.random.RandomState(seed); parts = {}
        for s in srcs:
            i = np.sort(rng.choice(len(D[s]["ytr"]), min(a.rows_per_source, len(D[s]["ytr"])), replace=False))
            parts[s] = (np.asarray(D[s]["Xtr"][i]), D[s]["ytr"][i])
        # sign-consistent features from SOURCE labels only
        auc = {s: np.array([roc_auc_score(parts[s][1], parts[s][0][:, j]) if parts[s][0][:, j].std() > 0 else 0.5 for j in range(43)]) for s in srcs}
        A0, A1 = auc[srcs[0]] - 0.5, auc[srcs[1]] - 0.5
        keep = np.where((np.abs(A0) > a.thr) & (np.abs(A1) > a.thr) & (np.sign(A0) == np.sign(A1)))[0]
        print(f"[{tgt} seed {seed}] sign-consistent features kept: {len(keep)}/43", flush=True)
        ysrc = np.concatenate([parts[s][1] for s in srcs])
        # B: per-domain standardised (stored X)
        XB = np.vstack([parts[s][0] for s in srcs]); TB = np.asarray(D[tgt]["Xte"])
        # A: common scaler in log space
        XL = np.vstack([to_log(s, parts[s][0]) for s in srcs]); sc = StandardScaler().fit(XL)
        XA = sc.transform(XL).astype(np.float32); TA = sc.transform(to_log(tgt, D[tgt]["Xte"])).astype(np.float32)
        yt = D[tgt]["yte"]; rows = []
        for var, Xtr, Xte, cols in [("A", XA, TA, np.arange(43)), ("B", XB, TB, np.arange(43)), ("C", XA, TA, keep), ("D", XB, TB, keep)]:
            if len(cols) == 0: continue
            for mname, fn in (("xgb", xgb_prob), ("mlp", mlp_prob)):
                p = fn(Xtr[:, cols], ysrc, Xte[:, cols], seed)
                rows.append(dict(variant=var, model=mname, n_features=int(len(cols)), auc=float(roc_auc_score(yt, p)), pr_auc=float(average_precision_score(yt, p))))
        res += [dict(target=tgt, seed=seed, kept=[FEATURE_NAMES[j] for j in keep], **r) for r in rows]; json.dump(res, open(out, "w"), indent=1)
        print(f"{tgt} seed {seed} done in {time.time()-t0:.0f}s: " + ", ".join(f"{r['variant']}/{r['model']}={r['auc']:.3f}" for r in rows), flush=True)
print("ALL DONE", flush=True)
