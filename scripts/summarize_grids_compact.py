"""Compact view of the XGBoost and MLP setting grids: ranges across all configurations, plus the worst configurations.
   python -m scripts.summarize_grids_compact"""
import json, collections, numpy as np
from pathlib import Path
for axis, model in (("xgb_grid", "xgb"), ("mlp_grid", "mlp")):
    f = Path(f"outputs/results/sensitivity_{axis}.json")
    if not f.exists(): print(f"[{axis}] no results"); continue
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in json.load(open(f)):
        if r["model"] == model: g[(r["cid"], r["variant"])][r["direction"]].append(r["auc"])
    cids = sorted({k[0] for k in g}); rows = []
    for c in cids:
        m = {v: {d: np.mean(x) for d, x in g[(c, v)].items()} for v in ("source", "domain", "coral") if (c, v) in g}
        if len(m) < 3: continue
        mean = lambda v: np.mean(list(m[v].values())); inv = lambda v: sum(a < .5 for a in m[v].values())
        rows.append((c.split(":", 1)[1], mean("source"), inv("source"), mean("domain") - mean("source"), inv("domain"), mean("coral") - mean("source"), inv("coral")))
    print(f"\n=== {axis} ({model}): {len(rows)} complete configurations, every direction averaged over seeds ===")
    a = np.array([r[1:] for r in rows])
    for i, n in enumerate(("source mean AUC", "source cells <0.5 (of 6)", "gain domain-source", "domain cells <0.5", "gain coral-source", "coral cells <0.5")):
        print(f"  {n:28s} min {a[:, i].min():+.3f}  median {np.median(a[:, i]):+.3f}  max {a[:, i].max():+.3f}")
    print(f"  configurations where coral does NOT beat source on mean AUC: {sum(r[5] <= 0 for r in rows)} of {len(rows)}")
    print(f"  configurations where domain does NOT beat source on mean AUC: {sum(r[3] <= 0 for r in rows)} of {len(rows)}")
    for lab, key, rev in (("lowest coral gain", 5, False), ("most coral cells <0.5", 6, True)):
        for r in sorted(rows, key=lambda r: r[key], reverse=rev)[:3]: print(f"  {lab:24s}: {r[0]:38s} source {r[1]:.3f} ({r[2]}/6)  domain {r[3]:+.3f} ({r[4]}/6)  coral {r[5]:+.3f} ({r[6]}/6)")
