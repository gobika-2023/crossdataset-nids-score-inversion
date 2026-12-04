"""Summarise baselines: mean AUC / TPR@1%FPR per direction and label, and inversion counts. Also the gap between the best zero-shot cell and the supervised ceiling.
   python -m scripts.summarize_baselines"""
import json, collections, numpy as np
from pathlib import Path
for axis in ("lr", "dann_grid", "ceiling"):
    f = Path(f"outputs/results/baselines_{axis}.json")
    if not f.exists(): print(f"[{axis}] no results yet"); continue
    R = json.load(open(f)); g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R: g[(r["label"], r["model"])][r["direction"]].append((r["auc"], r["tpr_fpr1"]))
    print(f"\n=== {axis} ===  mean AUC over seeds, per direction; summary = mean over directions (cells with AUC < 0.5)")
    ds = sorted({d for v in g.values() for d in v}); print(f"{'label':28s}{'model':6s}" + "".join(f"{d:>13s}" for d in ds) + "     mean (inv)   TPR@1%")
    for (lab, m), dd in g.items():
        a = [np.mean([x[0] for x in dd[d]]) if d in dd else np.nan for d in ds]; t = [np.mean([x[1] for x in dd[d]]) for d in dd]
        print(f"{lab:28s}{m:6s}" + "".join(f"{x:>13.3f}" for x in a) + f"   {np.nanmean(a):.3f} ({sum(x < .5 for x in a if x == x)}/{sum(x == x for x in a)})   {np.mean(t):.3f}")
