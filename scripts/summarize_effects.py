"""Effect sizes with confidence intervals and PR-AUC for any results json (norm_alternatives_v2*.json or alignment_ablation.json).
   python -m scripts.summarize_effects outputs/results/alignment_ablation.json
Unit of observation: the mean over seeds for one transfer direction (6 per model). Mean difference vs 'source' with a 95% t-interval over the 6 direction means
(df = 5; the six directions share three datasets, so they are not independent networks and the interval is indicative, not a claim of generality)."""
import json, sys, collections, numpy as np
from scipy import stats
path = sys.argv[1] if len(sys.argv) > 1 else "outputs/results/norm_alternatives_v2.json"
r = json.load(open(path)); g = collections.defaultdict(list)
for x in r: g[(x["model"], x["variant"], x["direction"])].append(x)
models = sorted({k[0] for k in g}); variants = []
for x in r:
    if x["variant"] not in variants: variants.append(x["variant"])
dirs = sorted({k[2] for k in g})
def dm(m, v, metric): return np.array([np.mean([x[metric] for x in g[(m, v, d)]]) for d in dirs if (m, v, d) in g])
for m in models:
    print(f"\n=== {m}: mean over 6 directions (seeds averaged) ===")
    print(f"{'variant':16}{'AUC':>7}{'<0.5':>6}{'PR-AUC':>8}{'TPR@1%':>8}{'TPR@5%':>8}   AUC diff vs source [95% CI]   improved")
    base = dm(m, "source", "auc")
    for v in variants:
        if (m, v, dirs[0]) not in g: continue
        a, p, t1, t5 = (dm(m, v, k) for k in ("auc", "pr_auc", "tpr_fpr1", "tpr_fpr5"))
        if v == "source": ci = "-"; imp = "-"
        else:
            d = a - base; se = d.std(ddof=1) / np.sqrt(len(d)); h = stats.t.ppf(0.975, len(d) - 1) * se
            ci = f"{d.mean():+.3f} [{d.mean()-h:+.3f}, {d.mean()+h:+.3f}]"; imp = f"{(d > 0).sum()}/{len(d)}"
        print(f"{v:16}{a.mean():>7.3f}{(a < 0.5).sum():>6}{p.mean():>8.3f}{t1.mean():>8.3f}{t5.mean():>8.3f}   {ci:30}{imp}")
