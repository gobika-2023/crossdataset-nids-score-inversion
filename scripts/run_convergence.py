"""
Training-convergence curves for the three source datasets (MLP, DANN, XGBoost), seed list default 13 17 42.
Per epoch (MLP/DANN): train loss, validation loss + AUC on a 10% held-out slice of the source training sample, and zero-shot AUC on the
two other datasets (source protocol and per-domain protocol). For DANN also class loss, domain loss and domain accuracy.
Per tree count (XGBoost): train/validation logloss and zero-shot AUC at 25/50/100/200/300 trees.
   python -m scripts.run_convergence --seeds 13 17 42 --epochs 12
Output: outputs/results/convergence.json (resume-safe per source/seed).
"""
import argparse, json, math, numpy as np, joblib, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from sklearn.metrics import roc_auc_score
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 42]); ap.add_argument("--train-rows", type=int, default=150000)
ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--eval-rows", type=int, default=100000)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); NF = len(FEATURE_NAMES)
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
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None
def auc(y, p): return float(roc_auc_score(y, p)) if y.min() != y.max() else float("nan")
def forward(feat, head, X):
    o = []
    with torch.no_grad():
        for i in range(0, len(X), 16384): o.append(torch.softmax(head(feat(torch.from_numpy(X[i:i+16384].astype(np.float32)).to(dev))), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)
def train_mlp(Xtr, ytr, Xva, yva, evals, seed, Xunl=None):
    torch.manual_seed(seed); h = 272
    feat = nn.Sequential(nn.Linear(NF, h), nn.GELU(), nn.Linear(h, h), nn.GELU()).to(dev); head = nn.Linear(h, 2).to(dev)
    dom = nn.Sequential(nn.Linear(h, 128), nn.GELU(), nn.Linear(128, 2)).to(dev) if Xunl is not None else None
    X = torch.from_numpy(Xtr.astype(np.float32)).to(dev); y = torch.from_numpy(ytr).long().to(dev)
    U = torch.from_numpy(Xunl.astype(np.float32)).to(dev) if Xunl is not None else None
    cnt = torch.bincount(y, minlength=2).float().clamp(min=1); w = (len(y) / (2.0 * cnt)).to(dev); lossf = nn.CrossEntropyLoss(weight=w); bs = 1024
    params = list(feat.parameters()) + list(head.parameters()) + (list(dom.parameters()) if dom is not None else [])
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4); total = a.epochs * math.ceil(len(y) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=total, pct_start=0.1); step = 0; hist = []
    Xva_t = torch.from_numpy(Xva.astype(np.float32)).to(dev); yva_t = torch.from_numpy(yva).long().to(dev)
    for ep in range(1, a.epochs + 1):
        feat.train(); perm = torch.randperm(len(y), device=dev); tl = cl = dl_sum = dacc = 0.0; nb = 0
        for i in range(0, len(y), bs):
            j = perm[i:i+bs]; opt.zero_grad(); f = feat(X[j]); closs = lossf(head(f), y[j]); loss = closs; dloss = torch.zeros(()); acc = 0.0
            if dom is not None:
                lam = 2.0 / (1.0 + math.exp(-10.0 * step / total)) - 1.0; u = U[torch.randint(0, len(U), (len(j),), device=dev)]
                fd = torch.cat([f, feat(u)]); dlab = torch.cat([torch.zeros(len(j)), torch.ones(len(j))]).long().to(dev); dout = dom(GRL.apply(fd, lam))
                dloss = nn.functional.cross_entropy(dout, dlab); loss = closs + dloss; acc = float((dout.argmax(1) == dlab).float().mean())
            loss.backward(); opt.step(); sch.step(); step += 1; tl += float(loss); cl += float(closs); dl_sum += float(dloss); dacc += acc; nb += 1
        feat.eval()
        with torch.no_grad(): vl = float(lossf(head(feat(Xva_t)), yva_t))
        rec = dict(epoch=ep, train_loss=tl / nb, class_loss=cl / nb, val_loss=vl, val_auc=auc(yva, forward(feat, head, Xva)))
        if dom is not None: rec.update(domain_loss=dl_sum / nb, domain_acc=dacc / nb)
        for k, (Xe, ye) in evals.items(): rec["zs_" + k] = auc(ye, forward(feat, head, Xe))
        hist.append(rec); print(f"  ep {ep:2d} loss {rec['train_loss']:.4f} val {vl:.4f} valAUC {rec['val_auc']:.4f} " + " ".join(f"{k} {rec['zs_'+k]:.3f}" for k in evals), flush=True)
    return hist

out = Path("outputs/results/convergence.json"); out.parent.mkdir(parents=True, exist_ok=True)
res = json.load(open(out)) if out.exists() else {}
rng0 = np.random.RandomState(0)
for src in ["unsw", "cic18", "cic17"]:
    for seed in a.seeds:
        key = f"{src}|{seed}"
        if key in res: continue
        rng = np.random.RandomState(seed); S = D[src]; n = min(a.train_rows, len(S["ytr"])); idx = np.sort(rng.choice(len(S["ytr"]), n, replace=False))
        Xs, ys = np.asarray(S["Xtr"][idx], dtype=np.float32), S["ytr"][idx]; perm = rng.permutation(n); nv = n // 10
        va, tr = perm[:nv], perm[nv:]; Xtr_, ytr_, Xva_, yva_ = Xs[tr], ys[tr], Xs[va], ys[va]
        ev_src, ev_dom, ev_unl = {}, {}, None; unl = {}
        for t in [t for t in D if t != src]:
            T = D[t]; m = min(a.eval_rows, len(T["yte"])); ti = np.sort(rng.choice(len(T["yte"]), m, replace=False))
            ev_src[f"{src}>{t}_source".replace(f"{src}>", "to_")] = (to_source(T["Xte"][ti], T["sc"], S["sc"]), T["yte"][ti])
            ev_dom[f"to_{t}_domain"] = (T["Xte"][ti].astype(np.float32), T["yte"][ti])
            ui = np.sort(rng.choice(len(T["ytr"]), min(50000, len(T["ytr"])), replace=False)); unl[t] = np.asarray(T["Xtr"][ui], dtype=np.float32)
        r = dict(source=src, seed=seed)
        print(f"=== MLP source={src} seed={seed}", flush=True)
        r["mlp_source_protocol"] = train_mlp(Xtr_, ytr_, Xva_, yva_, ev_src, seed)
        print(f"=== MLP evaluated per-domain (same training, per-domain eval) source={src} seed={seed}", flush=True)
        r["mlp_domain_protocol"] = train_mlp(Xtr_, ytr_, Xva_, yva_, ev_dom, seed)
        for t in unl:
            print(f"=== DANN source={src} -> {t} seed={seed}", flush=True)
            r[f"dann_{t}"] = train_mlp(Xtr_, ytr_, Xva_, yva_, {f"to_{t}_domain": ev_dom[f"to_{t}_domain"]}, seed, Xunl=unl[t])
        print(f"=== XGBoost source={src} seed={seed}", flush=True)
        pos = max(int(ytr_.sum()), 1)
        m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=(len(ytr_) - pos) / pos,
                              tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0, eval_metric="logloss")
        m.fit(Xtr_, ytr_, eval_set=[(Xtr_, ytr_), (Xva_, yva_)], verbose=False); ev = m.evals_result()
        xr = dict(train_logloss=ev["validation_0"]["logloss"], val_logloss=ev["validation_1"]["logloss"], checkpoints={})
        for nt in [25, 50, 100, 200, 300]:
            row = dict(val_auc=auc(yva_, m.predict_proba(Xva_, iteration_range=(0, nt))[:, 1]))
            for k, (Xe, ye) in ev_src.items(): row["zs_" + k] = auc(ye, m.predict_proba(Xe, iteration_range=(0, nt))[:, 1])
            for k, (Xe, ye) in ev_dom.items(): row["zs_" + k] = auc(ye, m.predict_proba(Xe, iteration_range=(0, nt))[:, 1])
            xr["checkpoints"][str(nt)] = row; print(f"  trees {nt:3d} valAUC {row['val_auc']:.4f} " + " ".join(f"{k} {v:.3f}" for k, v in row.items() if k.startswith("zs_")), flush=True)
        r["xgb"] = xr; res[key] = r; json.dump(res, open(out, "w"))
print("ALL DONE")
