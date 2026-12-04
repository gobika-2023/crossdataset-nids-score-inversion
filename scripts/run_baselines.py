"""
Stronger baselines and a supervised ceiling for the zero-shot comparison. 6 directions (and 3 in-domain ceilings) x seeds. Nothing here uses target labels for training or model selection
except the ceiling, which is the supervised reference.
  lr          logistic regression (linear model) under source | domain | coral | rank       -> is the normalisation effect specific to MLP/XGBoost?
  dann_grid   DANN over a fixed grid: adversarial strength {0.1,1,3} x epochs {12,30}; ALL configurations are reported, none is selected with target labels
  ceiling     supervised in-domain reference: train on 150k labelled target train rows, test on the target test split (XGBoost, MLP)
   python -m scripts.run_baselines --axis all --seeds 13 17 23 31 42
Output: outputs/results/baselines_<axis>.json (resume-safe)
"""
import argparse, json, math, time, itertools, numpy as np, joblib, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import QuantileTransformer
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--axis", default="all", choices=["all", "lr", "dann_grid", "ceiling"]); ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--train-rows", type=int, default=150000)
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

def to_source(X, tsc, ssc):
    Xl = tsc.inverse_transform(np.asarray(X, dtype=np.float64))
    Xl[:, LOG1P_IDX] = np.expm1(Xl[:, LOG1P_IDX]); Xl[:, LOG1P_IDX] = np.log1p(np.maximum(Xl[:, LOG1P_IDX], 0.0))
    return ssc.transform(Xl).astype(np.float32)
def msqrt(C, inv=False):
    w, V = np.linalg.eigh(C); w = np.clip(w, 1e-6, None); return (V * (w ** (-0.5 if inv else 0.5))) @ V.T
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None
def mlp_prob(Xtr, ytr, Xte, seed, Xunl=None, dscale=1.0, epochs=12):
    torch.manual_seed(seed); h = 272
    feat = nn.Sequential(nn.Linear(NF, h), nn.GELU(), nn.Linear(h, h), nn.GELU()).to(dev); head = nn.Linear(h, 2).to(dev)
    dom = nn.Sequential(nn.Linear(h, 128), nn.GELU(), nn.Linear(128, 2)).to(dev) if Xunl is not None else None
    X = torch.from_numpy(Xtr.astype(np.float32)).to(dev); y = torch.from_numpy(ytr).long().to(dev)
    U = torch.from_numpy(Xunl.astype(np.float32)).to(dev) if Xunl is not None else None
    cnt = torch.bincount(y, minlength=2).float().clamp(min=1); lossf = nn.CrossEntropyLoss(weight=(len(y) / (2.0 * cnt)).to(dev)); bs = 1024
    params = list(feat.parameters()) + list(head.parameters()) + (list(dom.parameters()) if dom is not None else [])
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4); total = epochs * math.ceil(len(y) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=total, pct_start=0.1); step = 0
    for _ in range(epochs):
        feat.train(); perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), bs):
            j = perm[i:i+bs]; opt.zero_grad(); f = feat(X[j]); loss = lossf(head(f), y[j])
            if dom is not None:
                lam = dscale * (2.0 / (1.0 + math.exp(-10.0 * step / total)) - 1.0); u = U[torch.randint(0, len(U), (len(j),), device=dev)]
                fd = torch.cat([f, feat(u)]); dl = torch.cat([torch.zeros(len(j)), torch.ones(len(j))]).long().to(dev)
                loss = loss + nn.functional.cross_entropy(dom(GRL.apply(fd, lam)), dl)
            loss.backward(); opt.step(); sch.step(); step += 1
    feat.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(Xte), 16384): o.append(torch.softmax(head(feat(torch.from_numpy(Xte[i:i+16384].astype(np.float32)).to(dev))), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)
def xgb_prob(Xtr, ytr, Xte, seed):
    pos = max(int(ytr.sum()), 1)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=(len(ytr) - pos) / pos,
                          tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
def lr_prob(Xtr, ytr, Xte, seed):
    m = LogisticRegression(max_iter=300, class_weight="balanced", C=1.0, solver="lbfgs"); m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return dict(auc=float(roc_auc_score(y, p)), tpr_fpr1=float(np.interp(0.01, fpr, tpr)), tpr_fpr5=float(np.interp(0.05, fpr, tpr)))
def draw(S, n, seed, off=0):
    rng = np.random.RandomState(seed + off); i = np.sort(rng.choice(len(S["ytr"]), min(n, len(S["ytr"])), replace=False)); return np.asarray(S["Xtr"][i]), S["ytr"][i]

def variant_inputs(var, Xs, Xt_unl, Xte, S, T, seed):
    if var == "source": return Xs, to_source(Xte, T["sc"], S["sc"])
    if var == "domain": return Xs, Xte
    if var == "coral":
        Cs = np.cov(Xs, rowvar=False) + 1e-3 * np.eye(NF); Ct = np.cov(Xt_unl, rowvar=False) + 1e-3 * np.eye(NF)
        return Xs, (Xte @ np.real(msqrt(Ct, inv=True) @ msqrt(Cs))).astype(np.float32)
    qs = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xs)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xt_unl)
    return qs.transform(Xs).astype(np.float32), qt.transform(Xte).astype(np.float32)

def jobs(axis):
    """yield (cid, direction, source_key, target_key, list of (label, variant, model, kwargs))"""
    for s, t in itertools.permutations(NAME, 2):
        if axis == "lr": yield f"lr", f"{s}>{t}", s, t, [(v, v, "lr", {}) for v in ("source", "domain", "coral", "rank")]
        elif axis == "dann_grid": yield "dann_grid", f"{s}>{t}", s, t, [(f"dann(scale={sc},ep={ep})", "dann", "mlp", dict(dscale=sc, epochs=ep)) for sc, ep in itertools.product((0.1, 1.0, 3.0), (12, 30))]
    if axis == "ceiling":
        for t in NAME: yield "ceiling", f"{t}>{t}", t, t, [("ceiling", "ceiling", m, {}) for m in ("xgb", "mlp")]

axes = ["lr", "dann_grid", "ceiling"] if a.axis == "all" else [a.axis]
for axis in axes:
    out = Path(f"outputs/results/baselines_{axis}.json"); out.parent.mkdir(parents=True, exist_ok=True)
    res = json.load(open(out)) if out.exists() else []; done = {(r["direction"], r["seed"]) for r in res}
    for cid, direction, s, t, specs in jobs(axis):
        S, T = D[s], D[t]
        for seed in a.seeds:
            if (direction, seed) in done: continue
            t0 = time.time(); Xs, ys = draw(S, a.train_rows, seed); Xt_unl, _ = draw(T, a.train_rows, seed, 1000); Xte = np.asarray(T["Xte"]); yte = T["yte"]; rows = []
            for label, var, model, kw in specs:
                if var == "ceiling": Xc, yc = draw(T, a.train_rows, seed, 2000); p = (xgb_prob(Xc, yc, Xte, seed) if model == "xgb" else mlp_prob(Xc, yc, Xte, seed))
                elif var == "dann": p = mlp_prob(Xs, ys, Xte, seed, Xunl=Xt_unl, **kw)
                else:
                    tr, te = variant_inputs(var, Xs, Xt_unl, Xte, S, T, seed); p = lr_prob(tr, ys, te, seed)
                rows.append(dict(label=label, variant=var, model=model, **metrics(yte, p)))
            res += [dict(axis=axis, direction=direction, seed=seed, **r) for r in rows]; json.dump(res, open(out, "w"))
            print(f"{axis} {direction} seed {seed} {time.time()-t0:.0f}s: " + ", ".join(f"{r['label']}/{r['model']}={r['auc']:.3f}" for r in rows), flush=True)
print("ALL DONE", flush=True)
