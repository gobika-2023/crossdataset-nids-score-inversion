import json, sys, collections, numpy as np
r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "outputs/results/three_dataset.json")); g = collections.defaultdict(list)
for x in r: g[(x["direction"], x["model"], x["method"], x["k"])].append((x["auc"], x["pr_auc"]))
print("=== ZERO-SHOT AUC (mean ± std over seeds; <0.5 = inverted) ===")
print(f"{'direction':14}{'MLP':>16}{'XGBoost':>16}")
for d in sorted({k[0] for k in g}):
    c = [np.array(g[(d, m, "zeroshot", 0)])[:, 0] for m in ("mlp", "xgb")]
    print(f"{d:14}" + "".join(f"{v.mean():>9.3f}±{v.std():.3f}" for v in c) + f"  n={len(c[0])}")
print("\n=== FEW-SHOT AUC: joint minus target_only (positive = source data helps) ===")
print(f"{'direction':14}{'model':6}" + "".join(f"{'k='+str(k):>10}" for k in (100, 500, 2000, 10000)))
for d in sorted({k[0] for k in g}):
    for m in ("mlp", "xgb"):
        cells = []
        for k in (100, 500, 2000, 10000):
            j, t = g.get((d, m, "joint", k)), g.get((d, m, "target_only", k))
            cells.append(f"{np.mean([x[0] for x in j]) - np.mean([x[0] for x in t]):>+10.4f}" if j and t else f"{'-':>10}")
        print(f"{d:14}{m:6}" + "".join(cells))
