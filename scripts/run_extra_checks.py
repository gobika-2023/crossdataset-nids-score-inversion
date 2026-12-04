"""
Extra checks requested by Reviewer 1 (ICCIDS 2027, paper 2108).  Same data, models, seeds and metrics as scripts.run_norm_alternatives_v2.

Run from the project root (the folder that contains src/ and data/), e.g.  ~/Documents/semantic_ids

  python -m scripts.run_extra_checks partial --seeds 13 17 23 31 42
      -> adds partial AUC (FPR <= 1 %) and a threshold chosen on SOURCE validation data (1 % FPR on source benign validation rows),
         applied to the target: reports the target TPR and the target FPR actually obtained.   Output: outputs/results/extra_partial.json
  python -m scripts.run_extra_checks epochs --seeds 13 17 23 31 42 --epoch-list 1 3 12 30
      -> MLP zero-shot AUC for source / domain / coral at each epoch budget.                      Output: outputs/results/extra_epochs.json
  python -m scripts.run_extra_checks share --seeds 13 17 23 31 42 --shares 0.10 0.50
      -> per-domain and CORAL fitted on unlabeled target rows subsampled to a fixed attack share (-1 = natural share, the main protocol; labels are used ONLY to
         build this control subsample, never for training).  'source' does not use target statistics and is the reference.
                                                                                                 Output: outputs/results/extra_share.json
  python -m scripts.run_extra_checks margin
      -> inversion counts with margins (AUC < 0.5 / 0.45 / 0.40) from outputs/results/norm_alternatives_v2.json (no training).

Options: --data-root data/processed  (default; use data/processed_split1 etc. for other splits)   --models xgb mlp   --smoke  (tiny run to test)
All outputs are resume-safe (a finished (direction, seed, setting) is skipped).
"""
import argparse, json, math, time, itertools, collections
from pathlib import Path
import numpy as np, joblib
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import QuantileTransformer

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["partial", "epochs", "share", "margin"])
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--train-rows", type=int, default=150000)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--epoch-list", type=int, nargs="+", default=[1, 3, 12, 30])
ap.add_argument("--shares", type=float, nargs="+", default=[-1, 0.10, 0.50], help="target attack share of the unlabeled alignment rows; -1 = natural (the main protocol)")
ap.add_argument("--variants", nargs="+", default=None)
ap.add_argument("--models", nargs="+", default=["xgb", "mlp"])
ap.add_argument("--data-root", default="data/processed")
ap.add_argument("--smoke", action="store_true", help="tiny run: 1 seed, 5000 rows, 1 epoch")
ap.add_argument("--results", default="outputs/results/norm_alternatives_v2.json", help="input for the margin mode")
a = ap.parse_args()

# ---------------------------------------------------------------- margin counts (no training)
if a.mode == "margin":
    R = json.load(open(a.results)); cell = collections.defaultdict(list)
    for r in R: cell[(r["model"], r["variant"], r["direction"])].append(r["auc"])
    mean = {k: float(np.mean(v)) for k, v in cell.items()}
    print(f"cells = mean AUC over seeds per direction; counts out of 6 per model, out of 12 for XGBoost + MLP (DANN is MLP only)\n")
    print(f"{'model':6}{'variant':8}{'mean AUC':>9}{'<0.50':>7}{'<0.45':>7}{'<0.40':>7}")
    tot = collections.defaultdict(lambda: [0, 0, 0, 0])
    for (m, v) in sorted({(k[0], k[1]) for k in mean}):
        x = [mean[k] for k in mean if k[0] == m and k[1] == v]
        c = [sum(i < t for i in x) for t in (0.5, 0.45, 0.40)]
        print(f"{m:6}{v:8}{np.mean(x):9.3f}{c[0]:7d}{c[1]:7d}{c[2]:7d}   (n={len(x)})")
        if m in ("xgb", "mlp"):
            for j in range(3): tot[v][j] += c[j]
            tot[v][3] += len(x)
    print("\nXGBoost + MLP together:")
    for v, c in tot.items(): print(f"  {v:8} <0.50: {c[0]}/{c[3]}   <0.45: {c[1]}/{c[3]}   <0.40: {c[2]}/{c[3]}")
    raise SystemExit

# ---------------------------------------------------------------- shared pipeline (copied from run_norm_alternatives_v2)
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES
import xgboost as xgb
if a.smoke: a.seeds = a.seeds[:1]; a.train_rows = 5000; a.epochs = 1; a.epoch_list = [1, 2]
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}; LOG1P_IDX = [IDX[n] for n in LOG1P_FEATURES]; NF = len(FEATURE_NAMES); COLS = np.arange(NF)
ROOT = Path(a.data_root); dirs = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and (p / "X_train.npy").exists())
def pick(pred):
    c = [d for d in dirs if pred(d.lower())]
    if len(c) != 1: raise SystemExit(f"cannot identify dataset folder among {dirs}: {c}")
    return c[0]
NAME = {"unsw": pick(lambda d: "unsw" in d), "cic18": pick(lambda d: "2018" in d or ("cicids" in d and "2017" not in d)), "cic17": pick(lambda d: "2017" in d)}
D = {}
for n, f in NAME.items():
    d = ROOT / f
    D[n] = dict(Xtr=np.load(d / "X_train.npy", mmap_mode="r"), ytr=np.load(d / "y_train.npy"), Xte=np.load(d / "X_test.npy"), yte=np.load(d / "y_test.npy"), sc=joblib.load(d / "scaler.joblib"))
    if a.mode == "partial": D[n]["Xva"] = np.load(d / "X_val.npy", mmap_mode="r"); D[n]["yva"] = np.load(d / "y_val.npy")

def to_source(X, tsc, ssc):
    Xl = tsc.inverse_transform(np.asarray(X, dtype=np.float64))
    Xl[:, LOG1P_IDX] = np.expm1(Xl[:, LOG1P_IDX]); Xl[:, LOG1P_IDX] = np.log1p(np.maximum(Xl[:, LOG1P_IDX], 0.0))
    return ssc.transform(Xl).astype(np.float32)
def msqrt(C, inv=False):
    w, V = np.linalg.eigh(C); w = np.clip(w, 1e-6, None); return (V * (w ** (-0.5 if inv else 0.5))) @ V.T
def coral_map(Xs, Xt_unl):
    Cs = np.cov(Xs, rowvar=False) + 1e-3 * np.eye(NF); Ct = np.cov(Xt_unl, rowvar=False) + 1e-3 * np.eye(NF)
    return np.real(msqrt(Ct, inv=True) @ msqrt(Cs))
def mlp_prob(Xtr, ytr, Xte, seed, epochs):
    import torch, torch.nn as nn
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.manual_seed(seed); h = 272
    feat = nn.Sequential(nn.Linear(NF, h), nn.GELU(), nn.Linear(h, h), nn.GELU()).to(dev); head = nn.Linear(h, 2).to(dev)
    X = torch.from_numpy(Xtr.astype(np.float32)).to(dev); y = torch.from_numpy(ytr).long().to(dev)
    cnt = torch.bincount(y, minlength=2).float().clamp(min=1); lossf = nn.CrossEntropyLoss(weight=(len(y) / (2.0 * cnt)).to(dev)); bs = 1024
    params = list(feat.parameters()) + list(head.parameters()); opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4); total = max(20, epochs * math.ceil(len(y) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=total, pct_start=0.1)
    for _ in range(epochs):
        feat.train(); perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), bs):
            j = perm[i:i + bs]; opt.zero_grad(); loss = lossf(head(feat(X[j])), y[j]); loss.backward(); opt.step(); sch.step()
    feat.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(Xte), 16384): o.append(torch.softmax(head(feat(torch.from_numpy(Xte[i:i + 16384].astype(np.float32)).to(dev))), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)
def xgb_prob(Xtr, ytr, Xte, seed, epochs=None):
    pos = max(int(ytr.sum()), 1)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=(len(ytr) - pos) / pos,
                          tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
FN = {"xgb": xgb_prob, "mlp": mlp_prob}
def score(mname, tr, ys, te, seed, epochs):
    return FN[mname](tr, ys, te, seed, epochs) if mname == "mlp" else xgb_prob(tr, ys, te, seed)

def prepare(S, T, seed, share=None):
    """returns Xs, ys, Xt_unl (the unlabeled target rows used to fit alignment), per the main protocol; with share, subsampled to that attack share"""
    rng = np.random.RandomState(seed)
    i = np.sort(rng.choice(len(S["ytr"]), min(a.train_rows, len(S["ytr"])), replace=False)); Xs, ys = np.asarray(S["Xtr"][i]), S["ytr"][i]
    n = min(a.train_rows, len(T["ytr"]))
    if share is None: j = np.sort(rng.choice(len(T["ytr"]), n, replace=False))
    else:
        pos = np.where(T["ytr"] == 1)[0]; neg = np.where(T["ytr"] == 0)[0]; k = int(round(share * n)); k = min(k, len(pos)); m = min(n - k, len(neg))
        j = np.sort(np.r_[rng.choice(pos, k, replace=False), rng.choice(neg, m, replace=False)])
    return Xs, ys, np.asarray(T["Xtr"][j]), T["ytr"][j]
def view(var, Xs, Xt_unl, Xte, S, T, seed, extra=None):
    """(train matrix, test matrix [, extra matrix mapped the same way]) for a variant"""
    ex = [] if extra is None else [extra]
    if var == "source": return (Xs, to_source(Xte, T["sc"], S["sc"])) + tuple(ex)
    if var == "domain": return (Xs, Xte) + tuple(ex)
    if var == "coral":
        M = coral_map(Xs, Xt_unl); return (Xs, (Xte @ M).astype(np.float32)) + tuple(ex)
    qs = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xs)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xt_unl)
    return (qs.transform(Xs).astype(np.float32), qt.transform(Xte).astype(np.float32)) + tuple(ex)
def raw_pauc(fpr, tpr, cut=0.01):
    k = fpr <= cut; f = np.r_[fpr[k], cut]; t = np.r_[tpr[k], np.interp(cut, fpr, tpr)]; return float(np.sum(np.diff(f) * (t[1:] + t[:-1]) / 2))
def save(res, out): Path(out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(out, "w"), indent=1)
def load(out): return json.load(open(out)) if Path(out).exists() else []
def pairs(): return itertools.permutations(NAME, 2)

# ---------------------------------------------------------------- partial AUC + source-calibrated threshold
if a.mode == "partial":
    out = "outputs/results/extra_partial.json" if not a.smoke else "outputs/results/extra_partial_smoke.json"; res = load(out); done = {(r["direction"], r["seed"], r["variant"], r["model"]) for r in res}
    variants = a.variants or ["source", "domain", "coral", "rank"]
    for s, t in pairs():
        S, T = D[s], D[t]; direction = f"{s}>{t}"
        for seed in a.seeds:
            t0 = time.time(); Xs, ys, Xt_unl, _ = prepare(S, T, seed); Xte, yte = np.asarray(T["Xte"]), T["yte"]
            Xva = np.asarray(S["Xva"]); yva = S["yva"]
            if a.smoke: Xva, yva = Xva[:20000], yva[:20000]
            for var in variants:
                for m in a.models:
                    if (direction, seed, var, m) in done: continue
                    # source-validation rows are mapped like the SOURCE training rows: identity for source/domain/coral, source quantile map for rank
                    if var == "rank":
                        qs = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xs)
                        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=seed).fit(Xt_unl)
                        tr, te, va = qs.transform(Xs).astype(np.float32), qt.transform(Xte).astype(np.float32), qs.transform(Xva).astype(np.float32)
                    else:
                        tr, te = view(var, Xs, Xt_unl, Xte, S, T, seed); va = Xva
                    p = score(m, tr, ys, np.vstack([va, te]), seed, a.epochs); pv, pt = p[:len(va)], p[len(va):]
                    thr = float(np.quantile(pv[yva == 0], 0.99))                      # 1 % FPR on source benign validation rows
                    fpr, tpr, _ = roc_curve(yte, pt)
                    res.append(dict(direction=direction, seed=seed, variant=var, model=m, auc=float(roc_auc_score(yte, pt)),
                                    pauc01_std=float(roc_auc_score(yte, pt, max_fpr=0.01)),          # McClish-standardised: 0.5 = chance, 1 = perfect
                                    pauc01_raw=raw_pauc(fpr, tpr),   # raw area under the ROC for FPR <= 1 % (max 0.01)
                                    src_thr=thr, tgt_tpr_at_src_thr=float((pt[yte == 1] >= thr).mean()), tgt_fpr_at_src_thr=float((pt[yte == 0] >= thr).mean())))
                    save(res, out)
            print(f"{direction} seed {seed} done in {time.time()-t0:.0f}s", flush=True)
    print("ALL DONE ->", out)

# ---------------------------------------------------------------- epoch sweep (MLP only; XGBoost has no epochs)
if a.mode == "epochs":
    out = "outputs/results/extra_epochs.json" if not a.smoke else "outputs/results/extra_epochs_smoke.json"; res = load(out); done = {(r["direction"], r["seed"], r["variant"], r["epochs"]) for r in res}
    variants = a.variants or ["source", "domain", "coral"]
    for s, t in pairs():
        S, T = D[s], D[t]; direction = f"{s}>{t}"
        for seed in a.seeds:
            t0 = time.time(); Xs, ys, Xt_unl, _ = prepare(S, T, seed); Xte, yte = np.asarray(T["Xte"]), T["yte"]
            for var in variants:
                tr, te = view(var, Xs, Xt_unl, Xte, S, T, seed)
                for ep in a.epoch_list:
                    if (direction, seed, var, ep) in done: continue
                    p = mlp_prob(tr, ys, te, seed, ep)
                    res.append(dict(direction=direction, seed=seed, variant=var, model="mlp", epochs=ep, auc=float(roc_auc_score(yte, p)))); save(res, out)
            print(f"{direction} seed {seed} done in {time.time()-t0:.0f}s", flush=True)
    print("ALL DONE ->", out)

# ---------------------------------------------------------------- attack-share-matched control
if a.mode == "share":
    out = "outputs/results/extra_share.json" if not a.smoke else "outputs/results/extra_share_smoke.json"; res = load(out); done = {(r["direction"], r["seed"], r["variant"], r["model"], r["share"]) for r in res}
    variants = a.variants or ["domain", "coral"]
    for s, t in pairs():
        S, T = D[s], D[t]; direction = f"{s}>{t}"
        for seed in a.seeds:
            t0 = time.time(); Xte, yte = np.asarray(T["Xte"]), T["yte"]
            for share in a.shares:
                Xs, ys, Xt_unl, yt_unl = prepare(S, T, seed, None if share < 0 else share)
                for var in variants:
                    if var == "domain":      # per-domain standardisation REFITTED on the subsample (the saved scaler was fitted on the full train split)
                        mu, sd = Xt_unl.mean(0), Xt_unl.std(0) + 1e-8; zt, zu = (Xte - mu) / sd, (Xt_unl - mu) / sd; tr, te = Xs, zt.astype(np.float32)
                    else:                    # coral: refit per-domain scaling and covariance on the subsample
                        mu, sd = Xt_unl.mean(0), Xt_unl.std(0) + 1e-8; zt, zu = (Xte - mu) / sd, (Xt_unl - mu) / sd; M = coral_map(Xs, zu); tr, te = Xs, (zt @ M).astype(np.float32)
                    for m in a.models:
                        if (direction, seed, var, m, share) in done: continue
                        p = score(m, tr, ys, te, seed, a.epochs)
                        res.append(dict(direction=direction, seed=seed, variant=var, model=m, share=share, auc=float(roc_auc_score(yte, p)),
                                        actual_share=float(yt_unl.mean()))); save(res, out)
            print(f"{direction} seed {seed} done in {time.time()-t0:.0f}s", flush=True)
    print("ALL DONE ->", out)
