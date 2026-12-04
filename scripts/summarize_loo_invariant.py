import json, collections, numpy as np
from scipy.stats import ttest_rel
r = json.load(open("outputs/results/loo_invariant.json")); g = collections.defaultdict(dict)
for x in r: g[(x["target"], x["model"], x["variant"])][x["seed"]] = x["auc"]
print("Zero-shot AUC on the UNSEEN target (mean ± std over seeds). A=common scaler B=per-domain scaler C,D=A,B + sign-consistent features")
print(f"{'target':8}{'model':6}" + "".join(f"{v:>14}" for v in "ABCD"))
for t in sorted({k[0] for k in g}):
    for m in ("xgb", "mlp"):
        print(f"{t:8}{m:6}" + "".join(f"{np.mean(list(g[(t,m,v)].values())):>8.3f}±{np.std(list(g[(t,m,v)].values())):.3f}" if (t, m, v) in g else f"{'-':>14}" for v in "ABCD"))
print("\nPaired differences vs baseline A (positive = better):")
for t in sorted({k[0] for k in g}):
    for m in ("xgb", "mlp"):
        for v in "BCD":
            if (t, m, v) in g and (t, m, "A") in g:
                s = sorted(set(g[(t, m, v)]) & set(g[(t, m, "A")])); d = np.array([g[(t, m, v)][i] - g[(t, m, "A")][i] for i in s])
                p = ttest_rel([g[(t, m, v)][i] for i in s], [g[(t, m, "A")][i] for i in s]).pvalue if len(s) > 2 else float("nan")
                print(f"  target={t:6}{m:5} {v} - A = {d.mean():+.4f}  (wins {int((d>0).sum())}/{len(d)}, p={p:.3f})")

print("\nDoes sign-consistent selection add anything on top of per-domain scaling?  D - B (positive = yes) and C - A:")
for t in sorted({k[0] for k in g}):
    for m in ("xgb", "mlp"):
        for hi, lo in (("D", "B"), ("C", "A")):
            if (t, m, hi) in g and (t, m, lo) in g:
                s = sorted(set(g[(t, m, hi)]) & set(g[(t, m, lo)])); x = [g[(t, m, hi)][i] for i in s]; y = [g[(t, m, lo)][i] for i in s]
                d = np.array(x) - np.array(y); p = ttest_rel(x, y).pvalue if len(s) > 2 else float("nan")
                print(f"  target={t:6}{m:5} {hi} - {lo} = {d.mean():+.4f}  (wins {int((d>0).sum())}/{len(d)}, p={p:.3f})")
