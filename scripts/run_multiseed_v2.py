"""Step 4: identical-protocol multi-seed comparison on a training subset (like your ablation),
MLP / RelationMLP-free minimal version: MLP vs SRSS(v1) vs SRSSNetV2 vs V2-noPrior vs V2-priorOnly.
   python -m scripts.run_multiseed_v2 --dataset unsw --train-rows 200000 --seeds 13 17 23 31 42 101 202 303 404 505
Test set is touched ONCE per run, checkpoint chosen by validation F1."""
import argparse, json, time, copy, numpy as np, torch, torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from src.models.relation_v2 import SRSSNetV2
from src.models.classifier import SRSSNet

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True); ap.add_argument("--train-rows", type=int, default=200000)
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--models", nargs="+", default=["mlp", "srss_v1", "v2", "v2_noprior", "v2_prior_only"])
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = Path("data/processed") / a.dataset
Xtr, ytr = np.load(d/"X_train.npy", mmap_mode="r"), np.load(d/"y_train.npy")
Xva, yva = np.load(d/"X_val.npy")[:50000], np.load(d/"y_val.npy")[:50000]
Xte, yte = np.load(d/"X_test.npy"), np.load(d/"y_test.npy")

def build(name):
    if name == "mlp": return nn.Sequential(nn.Linear(43, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2))
    if name == "srss_v1": return SRSSNet(dim=64, depth=2, dropout=0.0)
    if name == "v2": return SRSSNetV2()
    if name == "v2_noprior": return SRSSNetV2(use_prior=False)
    if name == "v2_prior_only": return SRSSNetV2(learn_residual=False)

@torch.no_grad()
def probs(m, X):
    m.eval(); o = []
    for i in range(0, len(X), 16384):
        o.append(torch.softmax(m(torch.from_numpy(np.ascontiguousarray(X[i:i+16384])).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)

res = []
for seed in a.seeds:
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(len(ytr), min(a.train_rows, len(ytr)), replace=False))
    X, y = torch.from_numpy(np.asarray(Xtr[idx])), torch.from_numpy(ytr[idx])
    w = torch.tensor(len(y) / (2.0 * np.bincount(ytr[idx])), dtype=torch.float32, device=dev)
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
            f = f1_score(yva, probs(m, Xva) >= 0.5)
            if f > best: best, best_state = f, copy.deepcopy(m.state_dict())
        m.load_state_dict(best_state); p = probs(m, Xte)
        r = dict(dataset=a.dataset, seed=seed, model=name, params=sum(q.numel() for q in m.parameters()),
                 val_f1=float(best), f1=float(f1_score(yte, p >= 0.5)), roc_auc=float(roc_auc_score(yte, p)),
                 pr_auc=float(average_precision_score(yte, p)), seconds=time.time() - t0)
        print(r, flush=True); res.append(r)
        json.dump(res, open(f"outputs/results/multiseed_v2_{a.dataset}.json", "w"), indent=1)
