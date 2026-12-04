"""
Day-based split on CIC-IDS-2017: train on Monday-Wednesday, test on Thursday-Friday, versus the random split.
NOTE: the days contain different attack families (Tue: FTP/SSH-Patator, Wed: DoS/Heartbleed, Thu: web attacks/infiltration,
Fri: Bot/PortScan/DDoS), so this is a harsh 'unseen attack family + later day' test, not a pure time test.
Needs data/processed/cicids2017/source_file_{train,val,test}.npy.
   python -m scripts.run_day_split --seeds 13 17 23 31 42
Output: outputs/results/day_split.json
"""
import argparse, json, math, numpy as np, joblib, torch, torch.nn as nn, xgboost as xgb
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 23, 31, 42])
ap.add_argument("--rows", type=int, default=150000); ap.add_argument("--epochs", type=int, default=12); a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = Path("data/processed/cicids2017")
if not (d / "source_file_train.npy").exists(): raise SystemExit("source_file_*.npy missing in data/processed/cicids2017 (re-extract from cicids2017_processed.zip)")
sc = joblib.load(d / "scaler.joblib")
X = np.vstack([np.load(d / f"X_{s}.npy") for s in ("train", "val", "test")]); y = np.concatenate([np.load(d / f"y_{s}.npy") for s in ("train", "val", "test")])
src = np.concatenate([np.load(d / f"source_file_{s}.npy", allow_pickle=True) for s in ("train", "val", "test")]).astype(str)
low = np.char.lower(src); train_day = np.char.find(low, "monday") >= 0
for k in ("tuesday", "wednesday"): train_day |= np.char.find(low, k) >= 0
test_day = (np.char.find(low, "thursday") >= 0) | (np.char.find(low, "friday") >= 0)
print(f"day split: train rows {train_day.sum():,} (attack {y[train_day].mean():.3f}), test rows {test_day.sum():,} (attack {y[test_day].mean():.3f})", flush=True)
XL = sc.inverse_transform(X.astype(np.float64)); sc2 = StandardScaler().fit(XL[train_day]); Xd = sc2.transform(XL).astype(np.float32)   # scaler refit on train days only
ntr = len(np.load(d / "y_train.npy")); nva = len(np.load(d / "y_val.npy"))
Xr_tr, yr_tr = X[:ntr], y[:ntr]; Xr_te, yr_te = X[ntr + nva:], y[ntr + nva:]

def mlp_prob(Xtr, ytr, Xte, seed):
    torch.manual_seed(seed); h = 272
    m = nn.Sequential(nn.Linear(43, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2)).to(dev)
    Xt = torch.from_numpy(Xtr.astype(np.float32)).to(dev); yt = torch.from_numpy(ytr).long().to(dev)
    cnt = torch.bincount(yt, minlength=2).float().clamp(min=1); lossf = nn.CrossEntropyLoss(weight=(len(yt) / (2.0 * cnt)).to(dev))
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); bs = 1024
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * math.ceil(len(yt) / bs), pct_start=0.1)
    for _ in range(a.epochs):
        m.train(); perm = torch.randperm(len(yt), device=dev)
        for i in range(0, len(yt), bs):
            j = perm[i:i+bs]; opt.zero_grad(); lossf(m(Xt[j]), yt[j]).backward(); opt.step(); sch.step()
    m.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(Xte), 16384): o.append(torch.softmax(m(torch.from_numpy(Xte[i:i+16384].astype(np.float32)).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(o)
def xgb_prob(Xtr, ytr, Xte, seed):
    pos = max(int(ytr.sum()), 1)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=(len(ytr) - pos) / pos,
                          tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
res = []
for seed in a.seeds:
    rng = np.random.RandomState(seed)
    ia = np.sort(rng.choice(np.where(train_day)[0], min(a.rows, int(train_day.sum())), replace=False)); te = np.where(test_day)[0]
    ir = np.sort(rng.choice(len(yr_tr), min(a.rows, len(yr_tr)), replace=False))
    for name, fn in (("xgb", xgb_prob), ("mlp", mlp_prob)):
        for split, (Xtr, ytr, Xte, yte) in {"day": (Xd[ia], y[ia], Xd[te], y[te]), "random": (Xr_tr[ir], yr_tr[ir], Xr_te, yr_te)}.items():
            p = fn(Xtr, ytr, Xte, seed)
            res.append(dict(seed=seed, model=name, split=split, auc=float(roc_auc_score(yte, p)), pr_auc=float(average_precision_score(yte, p)), f1=float(f1_score(yte, p > 0.5))))
            print(f"seed {seed} {name} {split}: AUC {res[-1]['auc']:.3f} PR-AUC {res[-1]['pr_auc']:.3f} F1 {res[-1]['f1']:.3f}", flush=True)
    Path("outputs/results").mkdir(parents=True, exist_ok=True); json.dump(res, open("outputs/results/day_split.json", "w"), indent=1)
print("\nMEAN over seeds:")
for name in ("xgb", "mlp"):
    for split in ("random", "day"):
        r = [x for x in res if x["model"] == name and x["split"] == split]
        print(f"  {name:4}{split:7} AUC {np.mean([x['auc'] for x in r]):.3f}  PR-AUC {np.mean([x['pr_auc'] for x in r]):.3f}  F1 {np.mean([x['f1'] for x in r]):.3f}")
print("ALL DONE")
