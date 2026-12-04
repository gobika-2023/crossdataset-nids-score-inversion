import json, collections, numpy as np
from scipy.stats import ttest_rel
r = json.load(open("outputs/results/joint_weighted.json")); g = collections.defaultdict(dict)
for x in r: g[(x["direction"], x["model"], x["method"], x["alpha"], x["k"])][x["seed"]] = x["auc"]
print("Joint (target rows up-weighted) minus target_only, AUC. Positive = source data helps. Mean over seeds (paired p in brackets)")
for m in ("xgb", "mlp"):
    for al in sorted({k[3] for k in g if k[2] == "joint_weighted"}):
        print(f"\n{m}  alpha={al}")
        print(f"{'direction':13}" + "".join(f"{'k='+str(k):>18}" for k in (100, 500, 2000)))
        for d in sorted({k[0] for k in g}):
            cells = []
            for k in (100, 500, 2000):
                j, t = g.get((d, m, "joint_weighted", al, k)), g.get((d, m, "target_only", 0.0, k))
                if j and t:
                    s = sorted(set(j) & set(t)); x = np.array([j[i] for i in s]); y = np.array([t[i] for i in s])
                    p = ttest_rel(x, y).pvalue if len(s) > 2 else float("nan"); cells.append(f"{(x - y).mean():>+9.4f} [{p:.2f}]  ")
                else: cells.append(f"{'-':>18}")
            print(f"{d:13}" + "".join(cells))

# Holm correction across the 6 directions, separately for each model x alpha x k (paired t-test over seeds, joint_weighted minus target_only)
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rk, i in enumerate(o): run = max(run, (m - rk) * ps[i]); adj[i] = min(1.0, run)
    return adj
print("\nHolm-corrected across directions (p_adj < 0.05): directions where joint is significantly better / worse than target_only")
for m in ("xgb", "mlp"):
    for al in sorted({k[3] for k in g if k[2] == "joint_weighted"}):
        for k in (100, 500, 2000):
            ds, ps, dirs = [], [], []
            for d in sorted({q[0] for q in g}):
                j, t = g.get((d, m, "joint_weighted", al, k)), g.get((d, m, "target_only", 0.0, k))
                if j and t:
                    s = sorted(set(j) & set(t))
                    if len(s) > 2:
                        x = np.array([j[i] for i in s]); y = np.array([t[i] for i in s]); ds.append((x - y).mean()); dirs.append(d)
                        ps.append(ttest_rel(x, y).pvalue if np.std(x - y) > 0 else 1.0)
            if ps:
                adj = holm(np.array(ps)); print(f"  {m:4} alpha={al} k={k:<5} better {sum(d > 0 and p < .05 for d, p in zip(ds, adj))}/{len(ps)}, worse {sum(d < 0 and p < .05 for d, p in zip(ds, adj))}/{len(ps)}; mean diff {np.mean(ds):+.4f}; smallest adj p {adj.min():.3f}")
