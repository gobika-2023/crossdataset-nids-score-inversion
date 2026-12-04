"""
Sensitivity of the zero-shot findings to model settings and dataset sampling. Variants: source | domain | coral (label-free). 6 directions x seeds.
Axes (run one at a time with --axis; every axis is resume-safe, stop and restart freely):
  rows      source training rows {10k,30k,75k,150k,300k,600k}                 (XGBoost + MLP, default hyper-parameters)
  balance   attack share of the source training sample {0.05,0.20,0.50}      (XGBoost + MLP)
  unl       number of UNLABELLED target rows used for the target statistics {500,2k,10k,50k,150k}; affects domain and coral only
            (domain = re-standardise the target with mean/std of those rows; coral = same, plus covariance from those rows)
  xgb_grid  full grid trees {100,300,600} x depth {3,6,9} x learning rate {0.05,0.1,0.3}     (XGBoost)
  mlp_grid  full grid width {64,272,1024} x epochs {4,12,30} x learning rate {3e-4,1e-3,3e-3} (MLP)
Defaults match the main experiments: 150k rows, natural class balance, XGBoost 300/6/0.1, MLP 272 units 12 epochs lr 1e-3, target stats from 150k rows.
   python -m scripts.run_sensitivity --axis rows --seeds 13 17 23 31 42
   python -m scripts.run_sensitivity --axis all          # all axes in the order above
Output: outputs/results/sensitivity_<axis>.json
"""
import argparse, json, math, time, itertools, numpy as np, joblib, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--axis", default="all", choices=["all", "rows", "balance", "unl", "xgb_grid", "mlp_grid"])
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev, flush=True)
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}; LOG1P_IDX = [IDX[n] for n in LOG1P_FEATURES]; NF = len(FEATURE_NAMES)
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

DEF = dict(rows=150000, share=None, unl=150000, trees=300, depth=6, lr=0.1, width=272, epochs=12, mlr=1e-3)
def cfgs(axis):
    out = []
    def add(tag, models, variants=("source", "domain", "coral"), **kw): out.append(dict(cid=f"{axis}:{tag}", axis=axis, models=models, variants=variants, **{**DEF, **kw}))
    if axis == "rows":
        for r in (10000, 30000, 75000, 150000, 300000, 600000): add(f"rows={r}", ("xgb", "mlp"), rows=r)
    elif axis == "balance":
        for s in (0.05, 0.20, 0.50): add(f"share={s}", ("xgb", "mlp"), share=s)
    elif axis == "unl":
        for u in (500, 2000, 10000, 50000, 150000): add(f"unl={u}", ("xgb", "mlp"), variants=("domain", "coral"), unl=u)
    elif axis == "xgb_grid":
        for t, d, l in itertools.product((100, 300, 600), (3, 6, 9), (0.05, 0.1, 0.3)): add(f"trees={t},depth={d},lr={l}", ("xgb",), trees=t, depth=d, lr=l)
    elif axis == "mlp_grid":
        for w, e, l in itertools.product((64, 272, 1024), (4, 12, 30), (3e-4, 1e-3, 3e-3)): add(f"width={w},epochs={e},lr={l}", ("mlp",), width=w, epochs=e, mlr=l)
    return out

def to_source(X, tsc, ssc):
    Xl = tsc.inverse_transform(np.asarray(X, dtype=np.float64))
    Xl[:, LOG1P_IDX] = np.expm1(Xl[:, LOG1P_IDX]); Xl[:, LOG1P_IDX] = np.log1p(np.maximum(Xl[:, LOG1P_IDX], 0.0))
    return ssc.transform(Xl).astype(np.float32)
def msqrt(C, inv=False):
    w, V = np.linalg.eigh(C); w = np.clip(w, 1e-6, None); return (V * (w ** (-0.5 if inv else 0.5))) @ V.T
def mlp_prob(Xtr, ytr, Xte, seed, c):
    torch.manual_seed(seed); h = c["width"]
    net = nn.Sequential(nn.Linear(NF, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2)).to(dev)
    X = torch.from_numpy(Xtr.astype(np.float32)).to(dev); y = torch.from_numpy(ytr).long().to(dev)
    cnt = torch.bincount(y, minlength=2).float().clamp(min=1); lossf = nn.CrossEntropyLoss(weight=(len(y) / (2.0 * cnt)).to(dev)); bs = 1024
    opt = torch.optim.AdamW(net.parameters(), c["mlr"], weight_decay=1e-4); total = c["epochs"] * math.ceil(len(y) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, c["mlr"], total_steps=total, pct_start=0.1)
    for _ in range(c["epochs"]):
        net.train(); perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), bs):
            j = perm[i:i+bs]; opt.zero_grad(); lossf(net(X[j]), y[j]).backward(); opt.step(); sch.step()
    net.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(Xte), 16384): o.append(torch.softmax(net(torch.from_numpy(Xte[i:i+16384]).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)
def xgb_prob(Xtr, ytr, Xte, seed, c):
    pos = max(int(ytr.sum()), 1)
    m = xgb.XGBClassifier(n_estimators=c["trees"], max_depth=c["depth"], learning_rate=c["lr"], subsample=0.8, colsample_bytree=0.8, scale_pos_weight=(len(ytr) - pos) / pos,
                          tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return dict(auc=float(roc_auc_score(y, p)), tpr_fpr1=float(np.interp(0.01, fpr, tpr)), tpr_fpr5=float(np.interp(0.05, fpr, tpr)))
def sample_source(S, c, seed):
    rng = np.random.RandomState(seed); y = S["ytr"]; n = min(c["rows"], len(y))
    if c["share"] is None: i = rng.choice(len(y), n, replace=False)
    else:
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; npos = min(int(round(c["share"] * n)), len(pos)); nneg = min(n - npos, len(neg))
        i = np.concatenate([rng.choice(pos, npos, replace=False), rng.choice(neg, nneg, replace=False)])
    i = np.sort(i); return np.asarray(S["Xtr"][i]), y[i]
FIT = dict(xgb=xgb_prob, mlp=mlp_prob)

axes = ["rows", "balance", "unl", "xgb_grid", "mlp_grid"] if a.axis == "all" else [a.axis]
for axis in axes:
    out = Path(f"outputs/results/sensitivity_{axis}.json"); out.parent.mkdir(parents=True, exist_ok=True)
    res = json.load(open(out)) if out.exists() else []; done = {(r["cid"], r["direction"], r["seed"]) for r in res}
    for c in cfgs(axis):
        for s, t in itertools.permutations(NAME, 2):
            S, T = D[s], D[t]; direction = f"{s}>{t}"
            for seed in a.seeds:
                if (c["cid"], direction, seed) in done: continue
                t0 = time.time(); Xs, ys = sample_source(S, c, seed); rng = np.random.RandomState(seed + 1000)
                j = np.sort(rng.choice(len(T["ytr"]), min(c["unl"], len(T["ytr"])), replace=False)); Xunl = np.asarray(T["Xtr"][j]); Xte = np.asarray(T["Xte"]); yte = T["yte"]; rows = []
                mu, sd = Xunl.mean(0), Xunl.std(0) + 1e-8     # target statistics from the unlabelled sample (in the target's own standardised space)
                for var in c["variants"]:
                    if var == "source": tr, te = Xs, to_source(Xte, T["sc"], S["sc"])
                    elif var == "domain": tr, te = Xs, ((Xte - mu) / sd).astype(np.float32)
                    else:
                        Z = (Xunl - mu) / sd; Cs = np.cov(Xs, rowvar=False) + 1e-3 * np.eye(NF); Ct = np.cov(Z, rowvar=False) + 1e-3 * np.eye(NF)
                        tr, te = Xs, (((Xte - mu) / sd) @ np.real(msqrt(Ct, inv=True) @ msqrt(Cs))).astype(np.float32)
                    for m in c["models"]: rows.append(dict(variant=var, model=m, **metrics(yte, FIT[m](tr, ys, te, seed, c))))
                res += [dict(cid=c["cid"], axis=axis, direction=direction, seed=seed, **r) for r in rows]; json.dump(res, open(out, "w"))
                print(f"{c['cid']} {direction} seed {seed} {time.time()-t0:.0f}s: " + ", ".join(f"{r['variant']}/{r['model']}={r['auc']:.3f}" for r in rows), flush=True)
print("ALL DONE", flush=True)
