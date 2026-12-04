"""
Which feature groups carry (or break) cross-dataset transfer?
Trains the param-matched MLP on SOURCE with (a) one group removed, (b) only that group kept, evaluates
in-domain + frozen transfer (same source-preprocessing protocol as run_transfer_study).
   python -m scripts.run_group_ablation --seeds 13 17 23 31 42
"""
import argparse, json, time, copy, numpy as np, torch, torch.nn as nn, joblib
from pathlib import Path
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from src.data.semantic_features import FEATURE_NAMES
from src.data.prepare_datasets import LOG1P_FEATURES
from src.models.semantic_relations import GROUPS

ap = argparse.ArgumentParser()
ap.add_argument("--train-rows", type=int, default=200000); ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=1024)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}; LOG1P_IDX = [IDX[n] for n in LOG1P_FEATURES]
G = {k: [IDX[n] for n in v] for k, v in GROUPS.items()}
G["density"] = [IDX[n] for n in ["bytes_per_packet", "fwd_bytes_per_packet", "bwd_bytes_per_packet"]]
covered = {i for v in G.values() for i in v}; missing = [n for n, i in IDX.items() if i not in covered]
print("features not in any group (always kept in 'drop', never in 'only'):", missing)

def settings():
    yield "all43", list(range(43))
    for g, ids in G.items():
        yield f"drop_{g}", [i for i in range(43) if i not in ids]
        yield f"only_{g}", sorted(ids)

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

@torch.no_grad()
def probs(m, X):
    m.eval(); o = []
    for i in range(0, len(X), 16384):
        o.append(torch.softmax(m(torch.from_numpy(np.ascontiguousarray(X[i:i+16384])).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)

def met(y, p): return dict(f1=float(f1_score(y, p >= 0.5)), roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)))

cache = {n: load(n) for n in ["unsw", "cicids"]}; res = []; out = Path("outputs/results/group_ablation.json")
for direction in ["unsw>cicids", "cicids>unsw"]:
    src, tgt = direction.split(">"); S, T = cache[src], cache[tgt]; Xtg = to_source_space(T["Xte"], T["scaler"], S["scaler"])
    for name, cols in settings():
        for seed in a.seeds:
            rng = np.random.RandomState(seed); idx = np.sort(rng.choice(len(S["ytr"]), min(a.train_rows, len(S["ytr"])), replace=False))
            X = torch.from_numpy(np.ascontiguousarray(np.asarray(S["Xtr"][idx])[:, cols])); y = torch.from_numpy(S["ytr"][idx])
            Xva, Xte, Xt = S["Xva"][:, cols], S["Xte"][:, cols], Xtg[:, cols]
            w = torch.tensor(len(y) / (2.0 * np.bincount(S["ytr"][idx])), dtype=torch.float32, device=dev)
            torch.manual_seed(seed); h = 272
            m = nn.Sequential(nn.Linear(len(cols), h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2)).to(dev)
            opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs * ((len(y) + a.batch - 1) // a.batch), pct_start=0.1)
            best, state = -1, None
            for ep in range(a.epochs):
                m.train(); perm = torch.randperm(len(y))
                for i in range(0, len(y), a.batch):
                    b = perm[i:i+a.batch]; opt.zero_grad()
                    nn.functional.cross_entropy(m(X[b].to(dev)), y[b].to(dev), weight=w).backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
                f = f1_score(S["yva"], probs(m, Xva) >= 0.5)
                if f > best: best, state = f, copy.deepcopy(m.state_dict())
            m.load_state_dict(state)
            r = dict(direction=direction, setting=name, n_features=len(cols), seed=seed, in_domain=met(S["yte"], probs(m, Xte)), transfer=met(T["yte"], probs(m, Xt)))
            res.append(r); json.dump(res, open(out, "w"), indent=1)
            print(direction, name, seed, "in-F1 %.4f trAUC %.4f" % (r["in_domain"]["f1"], r["transfer"]["roc_auc"]), flush=True)
