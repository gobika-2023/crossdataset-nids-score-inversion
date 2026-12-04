"""Compare the main comparison across independent data splits. Split 42 is the original split (outputs/results/norm_alternatives_v2.json, seeds 13 17 23 31 42; restricted to seeds 13 17 42 for comparability).
   python -m scripts.summarize_splits"""
import json, glob, re, collections, numpy as np
files = {42: "outputs/results/norm_alternatives_v2.json"}
for f in sorted([g for g in glob.glob("outputs/results/split_validation_s*.json") if "contaminated" not in g]): files[int(re.search(r"_s(\d+)\.json", f).group(1))] = f
SEEDS = {13, 17, 42}; table = collections.defaultdict(dict)
for sp, f in files.items():
    r = [x for x in json.load(open(f)) if x["seed"] in SEEDS]; g = collections.defaultdict(list)
    for x in r: g[(x["model"], x["variant"], x["direction"])].append(x["auc"])
    for m in ("xgb", "mlp"):
        for v in ("source", "domain", "coral", "dann"):
            a = np.array([np.mean(g[(m, v, d)]) for d in sorted({k[2] for k in g}) if (m, v, d) in g])
            if len(a): table[(m, v)][sp] = (a.mean(), int((a < 0.5).sum()), len(a))
sps = sorted(files); print("split ids:", sps, " (42 = original split)")
print(f"{'model':6}{'variant':9}" + "".join(f"  split {s}: AUC / <0.5" for s in sps) + "   mean over splits +- sd")
for (m, v), d in sorted(table.items()):
    vals = [d[s][0] for s in sps if s in d]
    print(f"{m:6}{v:9}" + "".join(f"  {d[s][0]:.3f} / {d[s][1]}/{d[s][2]}      " if s in d else "  -   " for s in sps) + f"   {np.mean(vals):.3f} +- {np.std(vals, ddof=1) if len(vals) > 1 else float('nan'):.3f}")
