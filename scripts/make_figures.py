"""
Publication figures from the saved result JSONs (matplotlib only; runs on CPU, also on Windows).
  Fig 1: zero-shot AUC heatmap (6 directions x 2 models, columns = source / domain / coral / rank), centred at 0.5
  Fig 2: label budget: AUC vs k for target_only and joint (per-domain scaling), mean over the 6 directions, band = min..max across directions
   python -m scripts.make_figures
Needs outputs/results/norm_alternatives.json and outputs/results/three_dataset_domain.json. Writes outputs/figures/*.png and *.pdf
"""
import json, collections, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = Path("outputs/figures"); out.mkdir(parents=True, exist_ok=True)
src_json = "outputs/results/norm_alternatives_v2.json" if Path("outputs/results/norm_alternatives_v2.json").exists() else "outputs/results/norm_alternatives.json"
r = json.load(open(src_json)); g = collections.defaultdict(list)
for x in r: g[(x["direction"], x["model"], x["variant"])].append(x["auc"])
V = [v for v in ["source", "domain", "coral", "rank", "dann"] if any(k[2] == v for k in g)]; dirs = sorted({k[0] for k in g}); rows = [(d, m) for d in dirs for m in ("xgb", "mlp")]
M = np.array([[np.mean(g[(d, m, v)]) if (d, m, v) in g else np.nan for v in V] for d, m in rows])
fig, ax = plt.subplots(figsize=(1.0 + 1.1 * len(V), 6.4)); im = ax.imshow(M, cmap="RdBu", vmin=0.0, vmax=1.0, aspect="auto")
ax.set_xticks(range(len(V))); ax.set_xticklabels(V); ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{d.replace('>', chr(8594))}  {m.upper() if m == 'xgb' else 'MLP'}" for d, m in rows], fontsize=8)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if not np.isnan(M[i, j]): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(M[i, j] - 0.5) > 0.3 else "black", fontweight="bold" if M[i, j] < 0.5 else "normal")
ax.set_title("Zero-shot AUC by normalisation (bold = inverted, AUC < 0.5)", fontsize=9); fig.colorbar(im, ax=ax, label="AUC", shrink=0.8); fig.tight_layout()
fig.savefig(out / "fig1_zero_shot_heatmap.png", dpi=300); fig.savefig(out / "fig1_zero_shot_heatmap.pdf"); plt.close(fig)

r2 = json.load(open("outputs/results/three_dataset_domain.json")); h = collections.defaultdict(lambda: collections.defaultdict(list))
for x in r2:
    if x["method"] in ("target_only", "joint"): h[(x["model"], x["method"], x["k"])][x["direction"]].append(x["auc"])
W = collections.defaultdict(lambda: collections.defaultdict(list))
wp = Path("outputs/results/joint_weighted.json")
if wp.exists():
    for x in json.load(open(wp)):
        if x["method"] == "joint_weighted" and x["alpha"] == 1.0: W[(x["model"], x["k"])][x["direction"]].append(x["auc"])
ks = sorted({k[2] for k in h}); fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
for ax, m in zip(axs, ("xgb", "mlp")):
    for meth, c in (("target_only", "#1b6ca8"), ("joint", "#c0392b")):
        per = np.array([[np.mean(h[(m, meth, k)][d]) for d in sorted(h[(m, meth, k)])] for k in ks])      # k x directions
        ax.plot(ks, per.mean(1), "-o", color=c, label={"target_only": "target only", "joint": "source + target"}[meth]); ax.fill_between(ks, per.min(1), per.max(1), color=c, alpha=0.15)
    wk = sorted(k for (mm, k) in W if mm == m)
    if wk: ax.plot(wk, [np.mean([np.mean(v) for v in W[(m, k)].values()]) for k in wk], "--s", color="#2e8b57", label="source + target, target up-weighted")
    ax.set_xscale("log"); ax.set_xlabel("labelled target flows k"); ax.set_title("XGBoost" if m == "xgb" else "MLP", fontsize=10); ax.grid(alpha=0.3)
axs[0].set_ylabel("AUC on target test"); fig.text(0.5, 0.005, "line = mean over 6 directions, band = min to max (shown for equal-weight runs); dashed = up-weighted, separate 3-seed run", ha="center", fontsize=7); axs[0].legend(fontsize=7, loc="lower right"); fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out / "fig2_label_budget.png", dpi=300); fig.savefig(out / "fig2_label_budget.pdf"); plt.close(fig); print("saved to", out)
