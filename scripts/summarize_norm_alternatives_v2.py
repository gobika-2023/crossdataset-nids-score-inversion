import json, sys, collections, numpy as np
from scipy.stats import ttest_rel
path = sys.argv[1] if len(sys.argv) > 1 else "outputs/results/norm_alternatives_v2.json"
r = json.load(open(path)); V = ["source", "domain", "coral", "rank", "dann"]
def tab(metric, title):
    g = collections.defaultdict(list)
    for x in r: g[(x["direction"], x["model"], x["variant"])].append(x[metric])
    print(f"\n{title} (mean over seeds)"); print(f"{'direction':13}{'model':6}" + "".join(f"{v:>9}" for v in V))
    for d in sorted({k[0] for k in g}):
        for m in ("xgb", "mlp"):
            print(f"{d:13}{m:6}" + "".join(f"{np.mean(g[(d,m,v)]):>9.3f}" if (d, m, v) in g else f"{'-':>9}" for v in V))
    return g
ga = tab("auc", "Zero-shot AUC"); gt = tab("tpr_fpr1", "Zero-shot TPR at 1% FPR"); tab("tpr_fpr5", "Zero-shot TPR at 5% FPR")
ci = [x["auc_ci_half"] for x in r if x["auc_ci_half"] == x["auc_ci_half"]]
print(f"\nBootstrap 95% CI half-width of AUC over test flows: median {np.median(ci):.4f}, max {np.max(ci):.4f}  (sampling noise of the test set; small => seed variance dominates)")
print("\nCells with AUC < 0.5 / cells with TPR@1%FPR < 0.05:")
for v in V:
    cells = [(d, m) for d in sorted({k[0] for k in ga}) for m in ("xgb", "mlp") if (d, m, v) in ga]
    if cells: print(f"  {v:7} AUC<0.5: {sum(np.mean(ga[(d,m,v)]) < 0.5 for d, m in cells)}/{len(cells)}   TPR@1%<0.05: {sum(np.mean(gt[(d,m,v)]) < 0.05 for d, m in cells)}/{len(cells)}")
print("\nPaired differences vs 'source' on TPR@1%FPR and AUC, mean over directions (improved in n/6):")
for m in ("xgb", "mlp"):
    for v in V[1:]:
        for name, g in (("AUC", ga), ("TPR@1%", gt)):
            ds = []
            for d in sorted({k[0] for k in g}):
                if (d, m, v) in g and (d, m, "source") in g:
                    n = min(len(g[(d, m, v)]), len(g[(d, m, "source")])); ds.append(np.mean(np.array(g[(d, m, v)][:n]) - np.array(g[(d, m, "source")][:n])))
            if ds: print(f"  {m:4}{v:7}{name:8} mean {np.mean(ds):+.3f} (improved in {sum(x > 0 for x in ds)}/{len(ds)})")
print("\nDANN vs domain / coral (MLP, AUC), per direction, paired over seeds:")
for d in sorted({k[0] for k in ga}):
    if (d, "mlp", "dann") not in ga: continue
    out = []
    for ref in ("domain", "coral"):
        n = min(len(ga[(d, "mlp", "dann")]), len(ga[(d, "mlp", ref)])); x = np.array(ga[(d, "mlp", "dann")][:n]); y = np.array(ga[(d, "mlp", ref)][:n])
        out.append(f"dann-{ref} {(x - y).mean():+.3f} (p={ttest_rel(x, y).pvalue:.3f})" if n > 2 else "n/a")
    print(f"  {d:13}" + "   ".join(out))
