"""python -m scripts.summarize_group_ablation"""
import json, collections, numpy as np
R = json.load(open("outputs/results/group_ablation.json")); G = collections.defaultdict(list)
for r in R: G[(r["direction"], r["setting"])].append(r)
for d in ["unsw>cicids", "cicids>unsw"]:
    base = np.mean([x["transfer"]["roc_auc"] for x in G[(d, "all43")]])
    print(f"\n{d}   (all43 transfer AUC = {base:.3f})\n{'setting':22s} nfeat  in-F1    trAUC (mean±sd)   Δ vs all43")
    for (dd, s), v in sorted(G.items()):
        if dd != d or not v: continue
        a = np.array([x["transfer"]["roc_auc"] for x in v]); f = np.mean([x["in_domain"]["f1"] for x in v])
        print(f"{s:22s} {v[0]['n_features']:4d}  {f:.4f}  {a.mean():.3f}±{a.std(ddof=1):.3f}   {a.mean()-base:+.3f}")
