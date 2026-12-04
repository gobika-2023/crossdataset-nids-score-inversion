"""
Joint training that UP-WEIGHTS the target rows. Per-domain-standardised features, 6 directions.
Target rows get total weight = alpha x total source weight (alpha 0.2 and 1.0). Compared with target_only (k labelled flows only).
   python -m scripts.run_joint_weighted --seeds 13 17 23
Output: outputs/results/joint_weighted.json  (resume-safe)
"""
import argparse, json, math, time, itertools, numpy as np, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23]); ap.add_argument("--ks", type=int, nargs="+", default=[100, 500, 2000])
ap.add_argument("--alphas", type=float, nargs="+", default=[0.2, 1.0]); ap.add_argument("--rows", type=int, default=150000); ap.add_argument("--epochs", type=int, default=12); a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path("data/processed"); dirs = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and (p / "X_train.npy").exists())
def pick(pred):
    c = [x for x in dirs if pred(x.lower())]
    if len(c) != 1: raise SystemExit(f"cannot identify dataset folder among {dirs}: {c}")
    return c[0]
NAME = {"unsw": pick(lambda x: "unsw" in x), "cic18": pick(lambda x: "2018" in x or ("cicids" in x and "2017" not in x)), "cic17": pick(lambda x: "2017" in x)}
D = {n: dict(Xtr=np.load(ROOT / f / "X_train.npy", mmap_mode="r"), ytr=np.load(ROOT / f / "y_train.npy"), Xte=np.load(ROOT / f / "X_test.npy"), yte=np.load(ROOT / f / "y_test.npy")) for n, f in NAME.items()}
def mlp_prob(Xtr, ytr, Xte, seed, sw, epochs, bs):
    torch.manual_seed(seed); h = 272
    m = nn.Sequential(nn.Linear(43, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2)).to(dev)
    X = torch.from_numpy(Xtr.astype(np.float32)).to(dev); y = torch.from_numpy(ytr).long().to(dev); w = torch.from_numpy(sw.astype(np.float32)).to(dev)
    cnt = torch.bincount(y, minlength=2).float().clamp(min=1); cw = (len(y) / (2.0 * cnt)).to(dev); lossf = nn.CrossEntropyLoss(weight=cw, reduction="none")
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * math.ceil(len(y) / bs), pct_start=0.1)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), bs):
            j = perm[i:i+bs]; opt.zero_grad(); (lossf(m(X[j]), y[j]) * w[j]).sum().div(w[j].sum()).backward(); opt.step(); sch.step()
    m.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(Xte), 16384): o.append(torch.softmax(m(torch.from_numpy(Xte[i:i+16384].astype(np.float32)).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)
def xgb_prob(Xtr, ytr, Xte, seed, sw, epochs, bs):
    pos = max(int(ytr.sum()), 1)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=(len(ytr) - pos) / pos,
                          tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    m.fit(Xtr, ytr, sample_weight=sw); return m.predict_proba(Xte)[:, 1]
out = Path("outputs/results/joint_weighted.json"); out.parent.mkdir(parents=True, exist_ok=True)
res = json.load(open(out)) if out.exists() else []; done = {(r["direction"], r["seed"]) for r in res}
for s, t in itertools.permutations(NAME, 2):
    S, T = D[s], D[t]; direction = f"{s}>{t}"
    for seed in a.seeds:
        if (direction, seed) in done: continue
        t0 = time.time(); rng = np.random.RandomState(seed)
        si = np.sort(rng.choice(len(S["ytr"]), min(a.rows, len(S["ytr"])), replace=False)); Xs, ys = np.asarray(S["Xtr"][si]), S["ytr"][si]
        perm = rng.permutation(len(T["ytr"])); rows = []
        for k in a.ks:
            ki = np.sort(perm[:k]); Xk, yk = np.asarray(T["Xtr"][ki]), T["ytr"][ki]
            if yk.sum() < 2 or (len(yk) - yk.sum()) < 2: continue
            bs = min(256, k); ep = max(20, math.ceil(400 / math.ceil(k / bs)))
            for mname, fn in (("xgb", xgb_prob), ("mlp", mlp_prob)):
                p = fn(Xk, yk, T["Xte"], seed, np.ones(k), ep, bs); rows.append(dict(model=mname, method="target_only", alpha=0.0, k=k, auc=float(roc_auc_score(T["yte"], p))))
                for al in a.alphas:
                    sw = np.concatenate([np.ones(len(ys)), np.full(k, al * len(ys) / k)])
                    p = fn(np.vstack([Xs, Xk]), np.concatenate([ys, yk]), T["Xte"], seed, sw, a.epochs, 1024)
                    rows.append(dict(model=mname, method="joint_weighted", alpha=al, k=k, auc=float(roc_auc_score(T["yte"], p))))
        res += [dict(direction=direction, seed=seed, **r) for r in rows]; json.dump(res, open(out, "w"), indent=1); print(f"{direction} seed {seed} done in {time.time()-t0:.0f}s", flush=True)
print("ALL DONE")
