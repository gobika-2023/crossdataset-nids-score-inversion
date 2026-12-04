"""python -m scripts.summarize_adaptation"""
import json, collections, numpy as np
R = json.load(open("outputs/results/adaptation_study.json")); G = collections.defaultdict(list)
for r in R: G[(r["direction"], r["method"], r["k"])].append(r)
def ms(v): v = np.array(v); return f"{v.mean():.3f}±{v.std(ddof=1) if len(v) > 1 else 0:.3f}"
for d in ["unsw>cicids", "cicids>unsw"]:
    print(f"\n=== {d} ===   (AUC / PR-AUC / F1 at threshold chosen on the k target labels)")
    print(f"{'method':14s} {'k':>6s}  {'AUC':>12s} {'PR-AUC':>12s} {'F1(thr)':>12s}  n  extra")
    for (dd, m, k), v in sorted(G.items(), key=lambda x: (x[0][1] != "zeroshot", x[0][1], x[0][2])):
        if dd != d: continue
        extra = f"feats kept {np.mean([x['n_feat'] for x in v]):.0f}" if m == "signsel" else ""
        print(f"{m:14s} {k:6d}  {ms([x['roc_auc'] for x in v]):>12s} {ms([x['pr_auc'] for x in v]):>12s} {ms([x['f1_thr'] for x in v]):>12s}  {len(v)}  {extra}")
