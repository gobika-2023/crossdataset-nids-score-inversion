"""
Per-feature attack-vs-benign AUC on UNSW test and CICIDS test, and whether the sign agrees.
AUC is invariant to per-feature monotonic transforms (log1p, StandardScaler), so processed arrays are fine.
   python -m scripts.feature_sign_analysis [--root data/processed]
DIAGNOSTIC only: uses test labels of BOTH datasets to explain why transfer fails.
"""
import argparse, csv, numpy as np
from pathlib import Path
from scipy.stats import rankdata, spearmanr
from src.data.semantic_features import FEATURE_NAMES
from src.models.semantic_relations import GROUPS

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/processed"); ap.add_argument("--out", default="outputs/results/feature_sign_analysis.csv")
ap.add_argument("--strong", type=float, default=0.10, help="|AUC-0.5| threshold for a 'meaningful' feature")
a = ap.parse_args()

def feat_auc(X, y):
    pos = y == 1; n1, n0 = pos.sum(), (~pos).sum(); out = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        r = rankdata(X[:, j]); out[j] = (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out

auc = {}
for ds in ["unsw", "cicids"]:
    d = Path(a.root) / ds; auc[ds] = feat_auc(np.load(d / "X_test.npy").astype(np.float64), np.load(d / "y_test.npy"))
grp = {n: g for g, ns in GROUPS.items() for n in ns}
for n in ["bytes_per_packet", "fwd_bytes_per_packet", "bwd_bytes_per_packet"]: grp[n] = "density"
grp.setdefault("duration", "timing")
au, ac = auc["unsw"], auc["cicids"]; du, dc = au - 0.5, ac - 0.5
rows = []
for i, n in enumerate(FEATURE_NAMES):
    strong = abs(du[i]) > a.strong and abs(dc[i]) > a.strong
    flip = strong and np.sign(du[i]) != np.sign(dc[i])
    rows.append((n, grp.get(n, "?"), au[i], ac[i], "FLIP" if flip else ("same" if strong else "weak")))
rows.sort(key=lambda r: ({"FLIP": 0, "same": 1, "weak": 2}[r[4]], -abs((r[2] - 0.5) * (r[3] - 0.5))))
print(f"{'feature':26s} {'group':11s} AUC_unsw AUC_cicids  status   (AUC>0.5: higher value => attack)")
for r in rows: print(f"{r[0]:26s} {r[1]:11s} {r[2]:8.3f} {r[3]:10.3f}  {r[4]}")
rho = spearmanr(du, dc)
print(f"\nSpearman corr of (AUC-0.5) across the 43 features, UNSW vs CICIDS: {rho.correlation:+.3f} (p={rho.pvalue:.3g})")
nf = sum(r[4] == "FLIP" for r in rows); ns = sum(r[4] == "same" for r in rows)
print(f"features strong in BOTH datasets (|AUC-0.5|>{a.strong}): same sign {ns}, OPPOSITE sign {nf}, weak in at least one {43-ns-nf}")
print("\nBy group (mean signed AUC-0.5):")
for g in sorted(set(grp.values())):
    ids = [i for i, n in enumerate(FEATURE_NAMES) if grp.get(n) == g]
    print(f"  {g:12s} unsw {du[ids].mean():+.3f}  cicids {dc[ids].mean():+.3f}")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["feature", "group", "auc_unsw", "auc_cicids", "status"]); w.writerows(rows)
print("saved", a.out)
