"""python -m scripts.summarize_multiseed outputs/results/multiseed_v2_unsw.json  -> mean±sd and paired tests vs MLP"""
import sys, json, numpy as np, collections
from scipy import stats
r = json.load(open(sys.argv[1])); by = collections.defaultdict(dict)
for x in r: by[x["model"]][x["seed"]] = x
for m, s in by.items():
    f = np.array([v["f1"] for v in s.values()]); print(f"{m:15s} F1 {f.mean():.4f} ± {f.std(ddof=1):.4f}  n={len(f)}  params={list(s.values())[0]['params']:,}  {np.mean([v['seconds'] for v in s.values()]):.0f}s/run")
base = by["mlp"]
for m, s in by.items():
    if m == "mlp": continue
    seeds = sorted(set(s) & set(base)); d = np.array([s[k]["f1"] - base[k]["f1"] for k in seeds])
    t = stats.ttest_1samp(d, 0); print(f"{m:15s} - mlp: mean diff {d.mean():+.4f}  p={t.pvalue:.3f}  wins {int((d>0).sum())}/{len(d)}")
