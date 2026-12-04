"""
Label-budget experiment WITHOUT same-capture leakage. For every target dataset that has capture-file labels (source_file_*.npy), hold out one capture file at a time:
the k labelled target flows are drawn only from the OTHER capture files, and the model is tested on every flow of the held-out file. (In CIC-IDS-2017 a file is a day with
mostly one attack family, so this is a harsh unseen-day, unseen-family test; compare with the random-split numbers in joint_weighted.json.)
Methods per fold, source, seed, k:  target_only (k labelled flows)  |  joint_weighted (source rows + k target rows, target total weight = 1.0 x source weight)
                                    |  zeroshot_domain (source model on the held-out file, each dataset in its own standardisation, no target labels)
Per-domain-standardised features, XGBoost and MLP. Folds whose held-out file has fewer than 50 benign or 50 attack flows are skipped (e.g. Monday in CIC-IDS-2017).
   python -m scripts.run_label_budget_heldout --seeds 13 17 23 31 42
Output: outputs/results/label_budget_heldout.json  (resume-safe)
"""
import argparse, json, math, time, numpy as np, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42]); ap.add_argument("--ks", type=int, nargs="+", default=[100, 500, 2000])
ap.add_argument("--rows", type=int, default=100000); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--min-class", type=int, default=50); a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev, flush=True)
ROOT = Path("data/processed"); dirs = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and (p / "X_train.npy").exists())
def pick(pred):
    c = [x for x in dirs if pred(x.lower())]
    if len(c) != 1: raise SystemExit(f"cannot identify dataset folder among {dirs}: {c}")
    return c[0]
NAME = {"unsw": pick(lambda x: "unsw" in x), "cic18": pick(lambda x: "2018" in x or ("cicids" in x and "2017" not in x)), "cic17": pick(lambda x: "2017" in x)}
D = {}
for n, f in NAME.items():
    d = ROOT / f; X = np.concatenate([np.load(d / f"X_{s}.npy", mmap_mode="r") for s in ("train", "val", "test")]); y = np.concatenate([np.load(d / f"y_{s}.npy") for s in ("train", "val", "test")])
    files = None
    if all((d / f"source_file_{s}.npy").exists() for s in ("train", "val", "test")): files = np.concatenate([np.load(d / f"source_file_{s}.npy", allow_pickle=True) for s in ("train", "val", "test")]).astype(str)
    D[n] = dict(X=X, y=y, files=files); print(n, "rows", len(y), "capture-file labels:", files is not None, flush=True)
TARGETS = [n for n in D if D[n]["files"] is not None]
if not TARGETS: raise SystemExit("no dataset has source_file_*.npy; nothing to hold out")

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
FIT = dict(xgb=xgb_prob, mlp=mlp_prob)
def score(y, p):
    fpr, tpr, _ = roc_curve(y, p); return dict(auc=float(roc_auc_score(y, p)), tpr_fpr1=float(np.interp(0.01, fpr, tpr)))

out = Path("outputs/results/label_budget_heldout.json"); out.parent.mkdir(parents=True, exist_ok=True)
res = json.load(open(out)) if out.exists() else []; done = {(r["target"], r["heldout"], r["seed"]) for r in res}
for t in TARGETS:
    T = D[t]; sources = [s for s in D if s != t]
    for f in sorted(set(T["files"])):
        te = np.where(T["files"] == f)[0]; yte = T["y"][te]
        if min(int(yte.sum()), int((1 - yte).sum())) < a.min_class: print(f"skip {t} fold {f}: too few of one class", flush=True); continue
        pool = np.where(T["files"] != f)[0]; Xte = np.asarray(T["X"][te])
        for seed in a.seeds:
            if (t, f, seed) in done: continue
            t0 = time.time(); rng = np.random.RandomState(seed); perm = rng.permutation(pool); rows = []
            S = {s: None for s in sources}
            for s in sources:
                si = np.sort(rng.choice(len(D[s]["y"]), min(a.rows, len(D[s]["y"])), replace=False)); S[s] = (np.asarray(D[s]["X"][si]), D[s]["y"][si])
            for k in a.ks:
                ki = np.sort(perm[:k]); Xk, yk = np.asarray(T["X"][ki]), T["y"][ki]
                if yk.sum() < 2 or (len(yk) - yk.sum()) < 2: continue
                bs = min(256, k); ep = max(20, math.ceil(400 / math.ceil(k / bs)))
                for m in ("xgb", "mlp"):
                    rows.append(dict(source="-", method="target_only", model=m, k=k, **score(yte, FIT[m](Xk, yk, Xte, seed, np.ones(k), ep, bs))))
                    for s in sources:
                        Xs, ys = S[s]; sw = np.concatenate([np.ones(len(ys)), np.full(k, len(ys) / k)])
                        rows.append(dict(source=s, method="joint_weighted", model=m, k=k, **score(yte, FIT[m](np.vstack([Xs, Xk]), np.concatenate([ys, yk]), Xte, seed, sw, a.epochs, 1024))))
            for s in sources:      # zero-shot reference, independent of k
                Xs, ys = S[s]
                for m in ("xgb", "mlp"): rows.append(dict(source=s, method="zeroshot_domain", model=m, k=0, **score(yte, FIT[m](Xs, ys, Xte, seed, np.ones(len(ys)), a.epochs, 1024))))
            res += [dict(target=t, heldout=f, seed=seed, n_test=int(len(te)), attack_share=float(yte.mean()), **r) for r in rows]; json.dump(res, open(out, "w"))
            print(f"{t} heldout {f} seed {seed} done in {time.time()-t0:.0f}s", flush=True)
print("ALL DONE", flush=True)
