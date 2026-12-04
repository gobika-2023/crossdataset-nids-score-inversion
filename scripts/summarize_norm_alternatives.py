import json, collections, numpy as np
from scipy.stats import ttest_rel
r = json.load(open("outputs/results/norm_alternatives.json")); g = collections.defaultdict(dict)
for x in r: g[(x["direction"], x["model"], x["variant"])][x["seed"]] = x["auc"]
V = ["source", "domain", "coral", "rank"]
print("Zero-shot AUC (mean over seeds); <0.5 = inverted")
print(f"{'direction':13}{'model':6}" + "".join(f"{v:>9}" for v in V))
below = collections.Counter(); tot = collections.Counter()
for d in sorted({k[0] for k in g}):
    for m in ("xgb", "mlp"):
        cells = []
        for v in V:
            if (d, m, v) in g:
                mu = np.mean(list(g[(d, m, v)].values())); cells.append(f"{mu:>9.3f}"); below[v] += mu < 0.5; tot[v] += 1
            else: cells.append(f"{'-':>9}")
        print(f"{d:13}{m:6}" + "".join(cells))
print("cells below 0.5: " + ", ".join(f"{v} {below[v]}/{tot[v]}" for v in V))
print("\nPaired (over seeds) improvement over 'source' protocol, mean across the 6 directions:")
for m in ("xgb", "mlp"):
    for v in V[1:]:
        ds = [np.mean([g[(d, m, v)][i] - g[(d, m, "source")][i] for i in set(g[(d, m, v)]) & set(g[(d, m, "source")])]) for d in sorted({k[0] for k in g}) if (d, m, v) in g and (d, m, "source") in g]
        print(f"  {m:4}{v:8} mean {np.mean(ds):+.3f}  (improved in {sum(x > 0 for x in ds)}/{len(ds)} directions)")

print("\nPer-direction paired tests vs 'source' (t-test over seeds, Holm-corrected within each model x variant across the 6 directions):")
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj
for m in ("xgb", "mlp"):
    for v in V[1:]:
        dirs, ds, ps = [], [], []
        for d in sorted({k[0] for k in g}):
            if (d, m, v) in g and (d, m, "source") in g:
                s = sorted(set(g[(d, m, v)]) & set(g[(d, m, "source")])); x = np.array([g[(d, m, v)][i] for i in s]); y = np.array([g[(d, m, "source")][i] for i in s])
                if len(s) > 2: dirs.append(d); ds.append((x - y).mean()); ps.append(ttest_rel(x, y).pvalue)
        if not ps: continue
        adj = holm(np.array(ps)); better = sum(1 for dd, p in zip(ds, adj) if dd > 0 and p < 0.05); worse = sum(1 for dd, p in zip(ds, adj) if dd < 0 and p < 0.05)
        print(f"  {m:4}{v:7} significantly better in {better}/{len(ps)} directions, significantly worse in {worse}/{len(ps)} (Holm p<0.05)")
        print("       " + "; ".join(f"{d}: {dd:+.3f} (p_adj={p:.3f})" for d, dd, p in zip(dirs, ds, adj)))
