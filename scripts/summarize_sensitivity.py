"""Summarise sensitivity runs. For every configuration: mean AUC over directions and seeds per variant/model, number of inverted direction cells (mean AUC < 0.5),
and the mean AUC gain of domain and coral over the source protocol. The claim is robust if inversion counts and gains keep their sign across the grid.
   python -m scripts.summarize_sensitivity [axis ...]"""
import json, sys, numpy as np
from pathlib import Path
from collections import defaultdict
axes = sys.argv[1:] or ["rows", "balance", "unl", "xgb_grid", "mlp_grid"]
for axis in axes:
    f = Path(f"outputs/results/sensitivity_{axis}.json")
    if not f.exists(): print(f"[{axis}] no results yet"); continue
    R = json.load(open(f)); by = defaultdict(lambda: defaultdict(list))
    for r in R: by[(r["cid"], r["model"], r["variant"])][r["direction"]].append(r["auc"])
    cids = sorted({k[0] for k in by}, key=lambda x: [r["cid"] for r in R].index(x)); print(f"\n=== {axis} ({len(R)} fits) ===")
    print(f"{'config':44s} {'model':5s} " + " ".join(f"{v:>16s}" for v in ("source", "domain", "coral")) + "   gain(dom) gain(coral)   seeds/dir")
    for cid in cids:
        for m in ("xgb", "mlp"):
            cell = {}
            for v in ("source", "domain", "coral"):
                d = by.get((cid, m, v))
                if d: cell[v] = {k: float(np.mean(x)) for k, x in d.items()}
            if not cell: continue
            k0 = (cid, m, next(iter(cell))); nseed = min(len(x) for x in by[k0].values())
            fmt = lambda v: f"{np.mean(list(cell[v].values())):.3f} ({sum(a < .5 for a in cell[v].values())}/{len(cell[v])} inv)" if v in cell else f"{'-':>16s}"
            g = lambda v: f"{np.mean([cell[v][k] - cell['source'][k] for k in cell[v]]):+.3f}" if v in cell and "source" in cell else "   -  "
            print(f"{cid.split(':',1)[1]:44s} {m:5s} " + " ".join(f"{fmt(v):>16s}" for v in ("source", "domain", "coral")) + f"   {g('domain'):>8s} {g('coral'):>10s}   {nseed}")
