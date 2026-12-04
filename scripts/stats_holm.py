"""
Holm-corrected paired tests on a norm_alternatives result file (v2 format, with or without dann), for AUC and TPR at 1% FPR.
Paired over seeds within direction; Holm correction across directions within each model and comparison.
  (1) every variant against 'source'     (2) dann against coral and against domain (MLP only)
   python -m scripts.stats_holm [outputs/results/norm_alternatives_v2.json]
"""
import json, sys, collections, numpy as np
from scipy.stats import ttest_rel
path = sys.argv[1] if len(sys.argv) > 1 else "outputs/results/norm_alternatives_v2.json"
R = json.load(open(path)); g = collections.defaultdict(dict)
for x in R: g[(x["direction"], x["model"], x["variant"])][x["seed"]] = x
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj
def compare(metric, a, b, models):
    for m in models:
        dirs, ds, ps = [], [], []
        for d in sorted({k[0] for k in g}):
            if (d, m, a) in g and (d, m, b) in g:
                s = sorted(set(g[(d, m, a)]) & set(g[(d, m, b)]))
                if len(s) > 2:
                    x = np.array([g[(d, m, a)][i][metric] for i in s]); y = np.array([g[(d, m, b)][i][metric] for i in s])
                    dirs.append(d); ds.append((x - y).mean()); ps.append(ttest_rel(x, y).pvalue if np.std(x - y) > 0 else 1.0)
        if not ps: continue
        adj = holm(np.array(ps)); bt = sum(d > 0 and p < .05 for d, p in zip(ds, adj)); wr = sum(d < 0 and p < .05 for d, p in zip(ds, adj))
        print(f"  {metric:9s} {m:4s} {a:7s} vs {b:7s}: better {bt}/{len(ps)}, worse {wr}/{len(ps)} (Holm p<0.05); mean diff {np.mean(ds):+.3f}; smallest raw p {min(ps):.3f} (adj {adj[int(np.argmin(ps))]:.3f})")
for metric in ("auc", "tpr_fpr1"):
    print(f"\n=== {metric}: variants against source ===")
    for v in ("domain", "coral", "rank", "dann"): compare(metric, v, "source", ("xgb", "mlp"))
    print(f"=== {metric}: dann against alignment (MLP) ===")
    compare(metric, "dann", "coral", ("mlp",)); compare(metric, "dann", "domain", ("mlp",))

# Global control: Holm over ALL tests against 'source' in the table (every model x variant x direction), reported next to the within-cell results above.
print("\n=== global Holm over all variant-vs-source tests (every model, variant and direction together) ===")
for metric in ("auc", "tpr_fpr1"):
    keys, ds, ps = [], [], []
    for m in ("xgb", "mlp"):
        for v in ("domain", "coral", "rank", "dann"):
            for d in sorted({k[0] for k in g}):
                if (d, m, v) in g and (d, m, "source") in g:
                    s = sorted(set(g[(d, m, v)]) & set(g[(d, m, "source")]))
                    if len(s) > 2:
                        x = np.array([g[(d, m, v)][i][metric] for i in s]); y = np.array([g[(d, m, "source")][i][metric] for i in s])
                        keys.append((m, v, d)); ds.append((x - y).mean()); ps.append(ttest_rel(x, y).pvalue if np.std(x - y) > 0 else 1.0)
    adj = holm(np.array(ps)); print(f"{metric}: {len(ps)} tests in total")
    for m in ("xgb", "mlp"):
        for v in ("domain", "coral", "rank", "dann"):
            idx = [i for i, k in enumerate(keys) if k[0] == m and k[1] == v]
            if idx: print(f"  {m:4s} {v:7s} better {sum(ds[i] > 0 and adj[i] < .05 for i in idx)}/{len(idx)}, worse {sum(ds[i] < 0 and adj[i] < .05 for i in idx)}/{len(idx)} (global Holm p<0.05)")
