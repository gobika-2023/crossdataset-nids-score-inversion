"""Exact paired tests, per direction. For every model x variant (domain, coral, rank, dann) vs 'source':
paired over seeds (same seed, same direction), two-sided paired t-test; effect = mean AUC difference and Cohen's dz (mean diff / SD of paired diffs).
Holm correction: (a) within each model x variant across the 6 directions, (b) globally across all tests.
Also: descriptive 95% t-interval over the six direction means (df=5); the six directions are NOT independent datasets.
   python -m scripts.pvalues_table            (reads outputs/results/norm_alternatives_v2.json)
"""
import json, collections, numpy as np
from scipy import stats
r = json.load(open("outputs/results/norm_alternatives_v2.json"))
g = collections.defaultdict(dict)
for x in r: g[(x["model"], x["variant"], x["direction"])][x["seed"]] = x["auc"]
dirs = sorted({k[2] for k in g})
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj
rows = []
for m in ("xgb", "mlp"):
    for v in ("domain", "coral", "rank", "dann"):
        if (m, v, dirs[0]) not in g: continue
        for d in dirs:
            a, b = g[(m, v, d)], g[(m, "source", d)]; ss = sorted(set(a) & set(b))
            x = np.array([a[s] for s in ss]); y = np.array([b[s] for s in ss]); df = x - y
            t, p = stats.ttest_rel(x, y); dz = df.mean() / df.std(ddof=1) if df.std(ddof=1) > 0 else float("nan")
            rows.append(dict(m=m, v=v, d=d, n=len(ss), diff=df.mean(), dz=dz, p=p))
for key in {(x["m"], x["v"]) for x in rows}:
    idx = [i for i, x in enumerate(rows) if (x["m"], x["v"]) == key]; adj = holm([rows[i]["p"] for i in idx])
    for i, a in zip(idx, adj): rows[i]["p_within"] = a
gl = holm([x["p"] for x in rows])
for x, a in zip(rows, gl): x["p_global"] = a
print(f"{len(rows)} tests; paired over seeds within a direction (n = number of seeds shown); Holm within model x variant (6 directions) and global.")
print(f"{'model':5} {'variant':8} {'direction':12} {'n':>2} {'AUC diff':>9} {'dz':>7} {'raw p':>9} {'Holm(within)':>13} {'Holm(global)':>13}")
for x in sorted(rows, key=lambda z: (z["m"], z["v"], z["d"])):
    print(f"{x['m']:5} {x['v']:8} {x['d']:12} {x['n']:>2} {x['diff']:+9.3f} {x['dz']:7.2f} {x['p']:9.2e} {x['p_within']:13.2e} {x['p_global']:13.2e}")
print("\nDescriptive interval over the six direction means (t, df=5), AUC difference vs source:")
for m in ("xgb", "mlp"):
    for v in ("domain", "coral", "rank", "dann"):
        if (m, v, dirs[0]) not in g: continue
        dm = np.array([np.mean([g[(m, v, d)][s] - g[(m, "source", d)][s] for s in sorted(set(g[(m, v, d)]) & set(g[(m, "source", d)]))]) for d in dirs])
        h = stats.t.ppf(0.975, len(dm) - 1) * dm.std(ddof=1) / np.sqrt(len(dm))
        print(f"  {m:4} {v:7} mean {dm.mean():+.3f}  95% CI [{dm.mean()-h:+.3f}, {dm.mean()+h:+.3f}]  improved in {(dm>0).sum()}/{len(dm)} directions")
