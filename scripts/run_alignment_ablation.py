"""
Alignment ablation (which part of the distribution shift does each step correct?). Variants: source | domain (mean+scale) | coral (mean+scale+covariance) | meanonly | varonly | coral_nocenter (covariance transform without removing the mean offset). XGBoost and MLP.
   python -m scripts.run_alignment_ablation --seeds 13 17 23 31 42
(derived from run_norm_alternatives_v2.py)
Original docstring: Zero-shot single-source transfer, reviewer-proofed. Variants (all label-free):
  source | domain | coral | rank        (as before)   + dann (domain-adversarial MLP, uses UNLABELED target train rows; MLP only)
Metrics per fit: AUC, PR-AUC, TPR at 1% and 5% FPR, and a bootstrap 95% CI half-width of the AUC over TEST FLOWS (50 resamples of 100k test rows).
--drop-proxy removes the 9 features that are proxies/derived-from-proxies on UNSW (IAT min/max x4, packet-size min/max/std proxies x3, IAT min/max asymmetry x2).
   python -m scripts.run_norm_alternatives_v2 --seeds 13 17 23 31 42
   python -m scripts.run_norm_alternatives_v2 --seeds 13 17 23 31 42 --drop-proxy
   python -m scripts.run_norm_alternatives_v2 --seeds 13 17 23 31 42 --drop-protocol   # drops is_tcp/is_udp/is_icmp (output ..._noprotocol.json)
Output: outputs/results/alignment_ablation.json. Resume-safe.
"""
import argparse, json, math, time, itertools, numpy as np, joblib, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.preprocessing import QuantileTransformer
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42]); ap.add_argument("--train-rows", type=int, default=150000)
ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--variants", nargs="+", default=["source", "domain", "coral", "meanonly", "varonly", "coral_nocenter"])
ap.add_argument("--drop-proxy", action="store_true"); ap.add_argument("--drop-protocol", action="store_true"); ap.add_argument("--boot", type=int, default=50)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev, "drop_proxy:", a.drop_proxy, flush=True)
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}; LOG1P_IDX = [IDX[n] for n in LOG1P_FEATURES]
PROXY = ["fwd_iat_min", "bwd_iat_min", "fwd_iat_max", "bwd_iat_max", "packet_size_min_proxy", "packet_size_max_proxy", "packet_size_std_proxy", "iat_min_asymmetry", "iat_max_asymmetry"]
PROTO = ["is_tcp", "is_udp", "is_icmp"]   # 0/1 indicators: per-domain z-scoring maps them to dataset-specific values (see Rayamajhi 2026, Sec. 5.4)
COLS = np.array([i for i, n in enumerate(FEATURE_NAMES) if not ((a.drop_proxy and n in PROXY) or (a.drop_protocol and n in PROTO))]); NF = len(COLS); print("features used:", NF, flush=True)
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
def mlp_prob(Xtr, ytr, Xte, seed, Xunl=None):
    torch.manual_seed(seed); h = 272
    feat = nn.Sequential(nn.Linear(NF, h), nn.GELU(), nn.Linear(h, h), nn.GELU()).to(dev); head = nn.Linear(h, 2).to(dev)
    dom = nn.Sequential(nn.Linear(h, 128), nn.GELU(), nn.Linear(128, 2)).to(dev) if Xunl is not None else None
    X = torch.from_numpy(Xtr.astype(np.float32)).to(dev); y = torch.from_numpy(ytr).long().to(dev)
    U = torch.from_numpy(Xunl.astype(np.float32)).to(dev) if Xunl is not None else None
    cnt = torch.bincount(y, minlength=2).float().clamp(min=1); lossf = nn.CrossEntropyLoss(weight=(len(y) / (2.0 * cnt)).to(dev)); bs = 1024
    params = list(feat.parameters()) + list(head.parameters()) + (list(dom.parameters()) if dom is not None else [])
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4); total = a.epochs * math.ceil(len(y) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=total, pct_start=0.1); step = 0
    for _ in range(a.epochs):
        feat.train(); perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), bs):
            j = perm[i:i+bs]; opt.zero_grad(); f = feat(X[j]); loss = lossf(head(f), y[j])
            if dom is not None:
                lam = 2.0 / (1.0 + math.exp(-10.0 * step / total)) - 1.0; u = U[torch.randint(0, len(U), (len(j),), device=dev)]
                fd = torch.cat([f, feat(u)]); dl = torch.cat([torch.zeros(len(j)), torch.ones(len(j))]).long().to(dev)
                loss = loss + nn.functional.cross_entropy(dom(GRL.apply(fd, lam)), dl)
            loss.backward(); opt.step(); sch.step(); step += 1
    feat.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(Xte), 16384): o.append(torch.softmax(head(feat(torch.from_numpy(Xte[i:i+16384].astype(np.float32)).to(dev))), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)
def xgb_prob(Xtr, ytr, Xte, seed, Xunl=None):
    pos = max(int(ytr.sum()), 1)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=(len(ytr) - pos) / pos,
                          tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
def metrics(y, p, seed):
    fpr, tpr, _ = roc_curve(y, p); rng = np.random.RandomState(seed); idx = rng.choice(len(y), min(100000, len(y)), replace=False); ys, ps = y[idx], p[idx]; b = []
    for _ in range(a.boot):
        r = rng.randint(0, len(ys), len(ys))
        if ys[r].min() != ys[r].max(): b.append(roc_auc_score(ys[r], ps[r]))
    return dict(auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)), tpr_fpr1=float(np.interp(0.01, fpr, tpr)),
                tpr_fpr5=float(np.interp(0.05, fpr, tpr)), auc_ci_half=float((np.percentile(b, 97.5) - np.percentile(b, 2.5)) / 2) if b else float("nan"))

tag = ("_noproxy" if a.drop_proxy else "") + ("_noprotocol" if a.drop_protocol else ""); out = Path(f"outputs/results/alignment_ablation{tag}.json"); out.parent.mkdir(parents=True, exist_ok=True)
res = json.load(open(out)) if out.exists() else []; done = {(r["direction"], r["seed"]) for r in res}
for s, t in itertools.permutations(NAME, 2):
    S, T = D[s], D[t]; direction = f"{s}>{t}"
    for seed in a.seeds:
        if (direction, seed) in done: continue
        t0 = time.time(); rng = np.random.RandomState(seed)
        i = np.sort(rng.choice(len(S["ytr"]), min(a.train_rows, len(S["ytr"])), replace=False)); Xs, ys = np.asarray(S["Xtr"][i]), S["ytr"][i]
        j = np.sort(rng.choice(len(T["ytr"]), min(a.train_rows, len(T["ytr"])), replace=False)); Xt_unl = np.asarray(T["Xtr"][j]); Xte = np.asarray(T["Xte"]); yte = T["yte"]; rows = []
        for var in a.variants:
            unl = None
            if var == "source": tr, te = Xs, to_source(Xte, T["sc"], S["sc"])
            elif var in ("domain", "dann"): tr, te = Xs, Xte; unl = Xt_unl[:, COLS] if var == "dann" else None
            elif var in ("meanonly", "varonly", "coral_nocenter"):
                Zu = to_source(Xt_unl, T["sc"], S["sc"])[:, COLS]; Z = to_source(Xte, T["sc"], S["sc"]); te = Z.copy(); tr = Xs   # work in the source-scaled space
                if var == "meanonly": te[:, COLS] = Z[:, COLS] - Zu.mean(0)                                   # match means only
                elif var == "varonly": te[:, COLS] = Z[:, COLS] / np.maximum(Zu.std(0), 1e-6)                 # match scales only, keep the mean offset
                else:
                    Cs = np.cov(Xs[:, COLS], rowvar=False) + 1e-3 * np.eye(NF); Ct = np.cov(Zu, rowvar=False) + 1e-3 * np.eye(NF)
                    te[:, COLS] = (Z[:, COLS] @ np.real(msqrt(Ct, inv=True) @ msqrt(Cs))).astype(np.float32)  # CORAL transform without removing the mean first
            elif var == "coral":
                Cs = np.cov(Xs[:, COLS], rowvar=False) + 1e-3 * np.eye(NF); Ct = np.cov(Xt_unl[:, COLS], rowvar=False) + 1e-3 * np.eye(NF)   # covariance over the KEPT columns only
                te = Xte.copy(); te[:, COLS] = (Xte[:, COLS] @ np.real(msqrt(Ct, inv=True) @ msqrt(Cs))).astype(np.float32); tr = Xs
            else:
                qs = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xs)
                qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xt_unl)
                tr, te = qs.transform(Xs).astype(np.float32), qt.transform(Xte).astype(np.float32)
            for mname, fn in (("xgb", xgb_prob), ("mlp", mlp_prob)):
                if var == "dann" and mname == "xgb": continue
                p = fn(tr[:, COLS], ys, te[:, COLS], seed, unl); rows.append(dict(variant=var, model=mname, **metrics(yte, p, seed)))
        res += [dict(direction=direction, seed=seed, **r) for r in rows]; json.dump(res, open(out, "w"), indent=1)
        print(f"{direction} seed {seed} done in {time.time()-t0:.0f}s: " + ", ".join(f"{r['variant']}/{r['model']}={r['auc']:.3f}" for r in rows), flush=True)
print("ALL DONE", flush=True)
