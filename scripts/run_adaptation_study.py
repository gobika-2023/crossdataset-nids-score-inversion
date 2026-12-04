"""
Few-shot adaptation study. Source-trained param-matched MLP vs ways of using k labelled TARGET flows
(k drawn from target TRAIN split, nested; evaluation on target TEST split only).
Methods: zeroshot, finetune_head, finetune_full, target_only, signsel (sign-consistency feature selection)
   python -m scripts.run_adaptation_study --seeds 13 17 23 31 42
"""
import argparse, json, time, copy, math, numpy as np, torch, torch.nn as nn, joblib
from pathlib import Path
from scipy.stats import rankdata
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--train-rows", type=int, default=200000); ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--ks", type=int, nargs="+", default=[100, 500, 2000, 10000]); ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--directions", nargs="+", default=["unsw>cicids", "cicids>unsw"]); ap.add_argument("--sel-thr", type=float, default=0.05)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}; LOG1P_IDX = [IDX[n] for n in LOG1P_FEATURES]

def load(ds):
    d = Path("data/processed") / ds
    return dict(Xtr=np.load(d/"X_train.npy", mmap_mode="r"), ytr=np.load(d/"y_train.npy"), Xva=np.load(d/"X_val.npy")[:50000],
                yva=np.load(d/"y_val.npy")[:50000], Xte=np.load(d/"X_test.npy"), yte=np.load(d/"y_test.npy"), scaler=joblib.load(d/"scaler.joblib"))

def to_source_space(X, tsc, ssc):
    out = []
    for i in range(0, len(X), 100000):
        Xl = tsc.inverse_transform(np.asarray(X[i:i+100000], dtype=np.float64))
        Xl[:, LOG1P_IDX] = np.expm1(Xl[:, LOG1P_IDX]); Xl[:, LOG1P_IDX] = np.log1p(np.maximum(Xl[:, LOG1P_IDX], 0.0))
        out.append(ssc.transform(Xl).astype(np.float32))
    return np.concatenate(out)

def make_model(n, h=272): return nn.Sequential(nn.Linear(n, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2)).to(dev)

@torch.no_grad()
def probs(m, X):
    m.eval(); o = []
    for i in range(0, len(X), 16384):
        o.append(torch.softmax(m(torch.from_numpy(np.ascontiguousarray(X[i:i+16384])).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)

def fit(m, X, y, epochs, lr, batch, params=None, val=None):
    X = torch.from_numpy(np.ascontiguousarray(X)); y = torch.from_numpy(np.asarray(y)).long()
    params = list(m.parameters()) if params is None else params
    opt = torch.optim.AdamW(params, lr, weight_decay=1e-4)
    cnt = np.bincount(y.numpy(), minlength=2); w = torch.tensor(len(y) / (2.0 * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * math.ceil(len(y) / batch), pct_start=0.1)
    best, state = -1, None
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(y))
        for i in range(0, len(y), batch):
            b = perm[i:i+batch]; opt.zero_grad()
            nn.functional.cross_entropy(m(X[b].to(dev)), y[b].to(dev), weight=w).backward()
            nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step()
        if val is not None:
            f = f1_score(val[1], probs(m, val[0]) >= 0.5)
            if f > best: best, state = f, copy.deepcopy(m.state_dict())
    if state is not None: m.load_state_dict(state)
    return m

def feat_auc(X, y):
    pos = y == 1; n1, n0 = int(pos.sum()), int((~pos).sum()); out = np.full(X.shape[1], 0.5)
    if n1 == 0 or n0 == 0: return out
    for j in range(X.shape[1]):
        r = rankdata(X[:, j]); out[j] = (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out

def select_cols(src_auc, Xk, yk, thr):
    ta = feat_auc(Xk, yk); keep = [j for j in range(43) if (src_auc[j] - 0.5) * (ta[j] - 0.5) > 0 and abs(ta[j] - 0.5) > thr]
    return keep if len(keep) >= 5 else list(range(43))

def evaluate(m, cols, Xte, yte, Xk, yk):
    p = probs(m, Xte[:, cols]); r = dict(roc_auc=float(roc_auc_score(yte, p)), pr_auc=float(average_precision_score(yte, p)),
                                         f1_05=float(f1_score(yte, p >= 0.5)))
    th = 0.5
    if Xk is not None and 0 < yk.sum() < len(yk):
        pk = probs(m, Xk[:, cols]); ths = np.linspace(0.05, 0.95, 19); th = float(ths[np.argmax([f1_score(yk, pk >= t) for t in ths])])
    r["f1_thr"] = float(f1_score(yte, p >= th)); r["thr"] = th; return r

cache = {n: load(n) for n in ["unsw", "cicids"]}; res = []; out = Path("outputs/results/adaptation_study.json"); out.parent.mkdir(parents=True, exist_ok=True)
def log(r): res.append(r); json.dump(res, open(out, "w"), indent=1); print(r["direction"], r["seed"], r["method"], r["k"], "AUC %.3f F1thr %.3f" % (r["roc_auc"], r["f1_thr"]), r.get("n_feat", 43), flush=True)

for direction in a.directions:
    src, tgt = direction.split(">"); S, T = cache[src], cache[tgt]
    Xte_t = to_source_space(T["Xte"], T["scaler"], S["scaler"]); yte_t = T["yte"]
    for seed in a.seeds:
        rng = np.random.RandomState(seed)
        idx = np.sort(rng.choice(len(S["ytr"]), min(a.train_rows, len(S["ytr"])), replace=False)); Xs, ys = np.asarray(S["Xtr"][idx]), S["ytr"][idx]
        tp = rng.permutation(len(T["ytr"]))[: max(a.ks)]; Xk_all = to_source_space(np.asarray(T["Xtr"][np.sort(tp)]), T["scaler"], S["scaler"]); yk_all = T["ytr"][np.sort(tp)]
        sh = rng.permutation(len(yk_all)); Xk_all, yk_all = Xk_all[sh], yk_all[sh]
        torch.manual_seed(seed); m0 = fit(make_model(43), Xs, ys, a.epochs, 2e-3, 1024, val=(S["Xva"], S["yva"]))
        base = dict(direction=direction, seed=seed)
        log({**base, "method": "zeroshot", "k": 0, **evaluate(m0, list(range(43)), Xte_t, yte_t, None, None)})
        src_auc = feat_auc(Xs[:50000].astype(np.float64), ys[:50000])
        for k in a.ks:
            Xk, yk = Xk_all[:k], yk_all[:k]; bs = int(min(256, max(16, k // 8)))
            m = copy.deepcopy(m0); fit(m, Xk, yk, 30, 2e-3, bs, params=list(m[4].parameters()))
            log({**base, "method": "finetune_head", "k": k, **evaluate(m, list(range(43)), Xte_t, yte_t, Xk, yk)})
            m = copy.deepcopy(m0); fit(m, Xk, yk, 15, 3e-4, bs)
            log({**base, "method": "finetune_full", "k": k, **evaluate(m, list(range(43)), Xte_t, yte_t, Xk, yk)})
            torch.manual_seed(seed); m = fit(make_model(43), Xk, yk, 30, 2e-3, bs)
            log({**base, "method": "target_only", "k": k, **evaluate(m, list(range(43)), Xte_t, yte_t, Xk, yk)})
            cols = select_cols(src_auc, Xk.astype(np.float64), yk, a.sel_thr)
            torch.manual_seed(seed); m = fit(make_model(len(cols)), Xs[:, cols], ys, a.epochs, 2e-3, 1024, val=(S["Xva"][:, cols], S["yva"]))
            log({**base, "method": "signsel", "k": k, "n_feat": len(cols), **evaluate(m, cols, Xte_t, yte_t, Xk, yk)})
