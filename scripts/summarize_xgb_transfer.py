import json, numpy as np, collections
r = json.load(open("outputs/results/xgb_transfer.json")); g = collections.defaultdict(list)
for x in r: g[(x["direction"], x["method"], x["k"])].append((x["auc"], x["pr_auc"]))
print(f"{'direction':14}{'method':13}{'k':>6}{'AUC':>16}{'PR-AUC':>16}  n")
for key in sorted(g):
    v = np.array(g[key]); print(f"{key[0]:14}{key[1]:13}{key[2]:>6}{v[:,0].mean():>9.3f}±{v[:,0].std():.3f}{v[:,1].mean():>9.3f}±{v[:,1].std():.3f}  {len(v)}")
