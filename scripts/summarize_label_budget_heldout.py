"""Held-out-file label budget. Per target: mean AUC over folds and seeds for target_only, joint_weighted (mean over the two sources) and zero-shot, per k and model; per-fold
table for target_only; and the random-split reference (target_only in joint_weighted.json, same target) so the leakage effect is visible.
   python -m scripts.summarize_label_budget_heldout"""
import json, collections, numpy as np
from pathlib import Path
R = json.load(open("outputs/results/label_budget_heldout.json")); ref = json.load(open("outputs/results/joint_weighted.json")) if Path("outputs/results/joint_weighted.json").exists() else []
for t in sorted({r["target"] for r in R}):
    Rt = [r for r in R if r["target"] == t]; folds = sorted({r["heldout"] for r in Rt}); print(f"\n=== target {t}: {len(folds)} held-out capture files, seeds {sorted({r['seed'] for r in Rt})} ===")
    for m in ("xgb", "mlp"):
        print(f"\n{m}: mean AUC over folds and seeds   (random-split reference = target_only, same target, from joint_weighted.json)")
        print(f"{'':14}" + "".join(f"{'k='+str(k):>10}" for k in (100, 500, 2000)))
        def agg(method, k):
            v = [r["auc"] for r in Rt if r["model"] == m and r["method"] == method and r["k"] == k]; return np.mean(v) if v else float("nan")
        zs = np.mean([r["auc"] for r in Rt if r["model"] == m and r["method"] == "zeroshot_domain"]) if any(r["method"] == "zeroshot_domain" for r in Rt) else float("nan")
        rr = {k: np.mean([x["auc"] for x in ref if x["direction"].endswith(">" + t) and x["model"] == m and x["method"] == "target_only" and x["k"] == k] or [np.nan]) for k in (100, 500, 2000)}
        print(f"{'target_only':14}" + "".join(f"{agg('target_only', k):>10.3f}" for k in (100, 500, 2000)))
        print(f"{'joint (w=1)':14}" + "".join(f"{agg('joint_weighted', k):>10.3f}" for k in (100, 500, 2000)))
        print(f"{'random split':14}" + "".join(f"{rr[k]:>10.3f}" for k in (100, 500, 2000)) + "   <- target_only, random split")
        print(f"{'zero-shot':14}{zs:>10.3f}   (no target labels, domain standardisation)")
    print(f"\nper held-out file, target_only AUC at k=100 / 500 (XGBoost | MLP), attack share of the file:")
    for f in folds:
        c = lambda m, k: np.mean([r["auc"] for r in Rt if r["heldout"] == f and r["model"] == m and r["method"] == "target_only" and r["k"] == k] or [np.nan])
        sh = np.mean([r["attack_share"] for r in Rt if r["heldout"] == f]); n = Rt[[r["heldout"] for r in Rt].index(f)]["n_test"]
        print(f"  {f[:48]:50s} n={n:>8,} attack={sh:.2f}   xgb {c('xgb',100):.3f}/{c('xgb',500):.3f}   mlp {c('mlp',100):.3f}/{c('mlp',500):.3f}")
