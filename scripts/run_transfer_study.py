"""
Transfer study: train on SOURCE (subset), evaluate in-domain test AND frozen transfer to TARGET test.
Models: mlp (22k), mlp_wide (~87k, param-matched to v2), v2, v2_noprior.
Mask:   all43  vs  mask6 (zero the 6 IAT min/max features whose meaning differs: UNSW uses mean copies).
   python -m scripts.run_transfer_study --seeds 13 17 23 31 42
No score flipping anywhere. Threshold fixed at 0.5 (AUC/PR-AUC are the main transfer metrics).
"""
import argparse, json, time, copy, numpy as np, torch, torch.nn as nn, joblib
from pathlib import Path
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from src.models.relation_v2 import SRSSNetV2
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--train-rows", type=int, default=200000)
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--models", nargs="+", default=["mlp", "mlp_wide", "v2", "v2_noprior"])
ap.add_argument("--masks", nargs="+", default=["all43", "mask6"])
ap.add_argument("--directions", nargs="+", default=["unsw>cicids", "cicids>unsw"])
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}
LOG1P_IDX = [IDX[n] for n in LOG1P_FEATURES]
MASK6 = [IDX[n] for n in ["fwd_iat_max", "bwd_iat_max", "fwd_iat_min", "bwd_iat_min", "iat_max_asymmetry", "iat_min_asymmetry"]]

def load(ds):
    d = Path("data/processed") / ds
    return dict(Xtr=np.load(d/"X_train.npy", mmap_mode="r"), ytr=np.load(d/"y_train.npy"),
                Xva=np.load(d/"X_val.npy")[:50000], yva=np.load(d/"y_val.npy")[:50000],
                Xte=np.load(d/"X_test.npy"), yte=np.load(d/"y_test.npy"), scaler=joblib.load(d/"scaler.joblib"))

def to_source_space(X_tgt, tgt_scaler, src_scaler):
    out = []
    for i in range(0, len(X_tgt), 100000):
        Xl = tgt_scaler.inverse_transform(np.asarray(X_tgt[i:i+100000], dtype=np.float64))
        Xl[:, LOG1P_IDX] = np.expm1(Xl[:, LOG1P_IDX])          # back to semantic units
        Xl[:, LOG1P_IDX] = np.log1p(np.maximum(Xl[:, LOG1P_IDX], 0.0))
        out.append(src_scaler.transform(Xl).astype(np.float32))
    return np.concatenate(out)

def build(name):
    if name == "mlp": return nn.Sequential(nn.Linear(43, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2))
    if name == "mlp_wide": return nn.Sequential(nn.Linear(43, 272), nn.GELU(), nn.Linear(272, 272), nn.GELU(), nn.Linear(272, 2))
    if name == "v2": return SRSSNetV2()
    if name == "v2_noprior": return SRSSNetV2(use_prior=False)

@torch.no_grad()
def probs(m, X):
    m.eval(); o = []
    for i in range(0, len(X), 16384):
        o.append(torch.softmax(m(torch.from_numpy(np.ascontiguousarray(X[i:i+16384])).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)

def metrics(y, p):
    return dict(f1=float(f1_score(y, p >= 0.5)), roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                attack_rate=float(y.mean()))

def apply_mask(X, mask):
    if mask == "mask6":
        X = np.array(X, dtype=np.float32, copy=True); X[:, MASK6] = 0.0
    return X

cache = {n: load(n) for n in ["unsw", "cicids"]}
res = []; out_path = Path("outputs/results/transfer_study.json"); out_path.parent.mkdir(parents=True, exist_ok=True)
for direction in a.directions:
    src, tgt = direction.split(">"); S, T = cache[src], cache[tgt]
    t0 = time.time(); Xtgt_src = to_source_space(T["Xte"], T["scaler"], S["scaler"]); print(f"{direction}: target converted in {time.time()-t0:.0f}s", flush=True)
    for mask in a.masks:
        Xva_m, Xte_m, Xtg_m = apply_mask(S["Xva"], mask), apply_mask(S["Xte"], mask), apply_mask(Xtgt_src, mask)
        for seed in a.seeds:
            rng = np.random.RandomState(seed)
            idx = np.sort(rng.choice(len(S["ytr"]), min(a.train_rows, len(S["ytr"])), replace=False))
            X = torch.from_numpy(apply_mask(np.asarray(S["Xtr"][idx]), mask)); y = torch.from_numpy(S["ytr"][idx])
            w = torch.tensor(len(y) / (2.0 * np.bincount(S["ytr"][idx])), dtype=torch.float32, device=dev)
            for name in a.models:
                torch.manual_seed(seed); m = build(name).to(dev)
                opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
                steps = a.epochs * ((len(y) + a.batch - 1) // a.batch)
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
                best, best_state, t0 = -1, None, time.time()
                for ep in range(a.epochs):
                    m.train(); perm = torch.randperm(len(y))
                    for i in range(0, len(y), a.batch):
                        b = perm[i:i+a.batch]
                        opt.zero_grad(); nn.functional.cross_entropy(m(X[b].to(dev)), y[b].to(dev), weight=w).backward()
                        nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
                    f = f1_score(S["yva"], probs(m, Xva_m) >= 0.5)           # source validation only
                    if f > best: best, best_state = f, copy.deepcopy(m.state_dict())
                m.load_state_dict(best_state)
                r = dict(direction=direction, mask=mask, seed=seed, model=name, params=sum(q.numel() for q in m.parameters()),
                         val_f1=float(best), seconds=time.time() - t0,
                         in_domain=metrics(S["yte"], probs(m, Xte_m)), transfer=metrics(T["yte"], probs(m, Xtg_m)))
                print(direction, mask, seed, name, "in-F1 %.4f | transfer AUC %.4f PR %.4f F1 %.4f" % (
                      r["in_domain"]["f1"], r["transfer"]["roc_auc"], r["transfer"]["pr_auc"], r["transfer"]["f1"]), flush=True)
                res.append(r); json.dump(res, open(out_path, "w"), indent=1)
