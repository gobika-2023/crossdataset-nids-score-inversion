"""Summarise outputs/results/per_family.json. For every target dataset and attack family: test flows, mean one-vs-benign AUC under source / domain / coral
(averaged over the source datasets and seeds), TPR@1%FPR under source and coral, and the number of (direction, seed) fits with AUC < 0.5 under source and coral."""
import json, collections, numpy as np
R = json.load(open("outputs/results/per_family.json")); cell = collections.defaultdict(list)
for r in R:
    tgt = r["direction"].split(">")[1]
    for fam, m in r["families"].items(): cell[(r["model"], tgt, fam, r["variant"])].append(m)
for model in ("xgb", "mlp"):
    print(f"\n### {model.upper()}  (mean over source datasets and seeds; n = target test flows of the family)")
    print("| target | family | n | AUC source | AUC domain | AUC coral | TPR@1% source | TPR@1% coral | <0.5 source | <0.5 coral |"); print("|---|---|---|---|---|---|---|---|---|---|")
    keys = sorted({(t, f) for (m, t, f, v) in cell if m == model})
    for t, f in keys:
        g = lambda v, k: np.mean([x[k] for x in cell.get((model, t, f, v), [])]) if cell.get((model, t, f, v)) else float("nan")
        c = lambda v: (sum(x["auc"] < 0.5 for x in cell.get((model, t, f, v), [])), len(cell.get((model, t, f, v), [])))
        n = cell[(model, t, f, "source")][0]["n"] if cell.get((model, t, f, "source")) else 0
        print(f"| {t} | {f} | {n:,} | {g('source','auc'):.3f} | {g('domain','auc'):.3f} | {g('coral','auc'):.3f} | {g('source','tpr_fpr1'):.3f} | {g('coral','tpr_fpr1'):.3f} | {c('source')[0]}/{c('source')[1]} | {c('coral')[0]}/{c('coral')[1]} |")
print("\nFamilies detected (TPR@1%FPR >= 0.5) after CORAL, per model:")
for model in ("xgb", "mlp"):
    ok = [(t, f) for (m, t, f, v), L in cell.items() if m == model and v == "coral" and np.mean([x["tpr_fpr1"] for x in L]) >= 0.5]
    print(" ", model, len(ok), "of", len({(t, f) for (m, t, f, v) in cell if m == model and v == "coral"}), sorted(ok))
