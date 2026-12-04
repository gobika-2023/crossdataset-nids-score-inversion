"""python -m scripts.summarize_transfer"""
import json, collections, numpy as np
from scipy import stats
R = json.load(open("outputs/results/transfer_study.json")); G = collections.defaultdict(dict)
for r in R: G[(r["direction"], r["mask"], r["model"])][r["seed"]] = r
def ms(v): v = np.array(v); return f"{v.mean():.4f}±{v.std(ddof=1) if len(v)>1 else 0:.4f}"
for key in sorted(G):
    s = list(G[key].values())
    print(f"{key[0]:12s} {key[1]:6s} {key[2]:11s} params={s[0]['params']:>7,} | in-domain F1 {ms([x['in_domain']['f1'] for x in s])} "
          f"| transfer AUC {ms([x['transfer']['roc_auc'] for x in s])} PR {ms([x['transfer']['pr_auc'] for x in s])} F1 {ms([x['transfer']['f1'] for x in s])}")
print("\nPAIRED (same seeds)")
for d in ["unsw>cicids", "cicids>unsw"]:
    for mk in ["all43", "mask6"]:
        for a, b in [("v2", "mlp_wide"), ("v2", "v2_noprior"), ("mlp_wide", "mlp")]:
            A, B = G.get((d, mk, a)), G.get((d, mk, b))
            if not A or not B: continue
            ks = sorted(set(A) & set(B))
            for lab, f in [("in-F1", lambda x: x["in_domain"]["f1"]), ("trAUC", lambda x: x["transfer"]["roc_auc"])]:
                diff = np.array([f(A[k]) - f(B[k]) for k in ks]); p = stats.ttest_1samp(diff, 0).pvalue if len(ks) > 1 else float("nan")
                print(f"{d:12s} {mk:6s} {a:9s}-{b:10s} {lab}: {diff.mean():+.4f} p={p:.3f} wins {int((diff>0).sum())}/{len(ks)}")
