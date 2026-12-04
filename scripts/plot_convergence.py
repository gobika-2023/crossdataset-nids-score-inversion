"""Figures and a compact table from outputs/results/convergence.json. Writes outputs/figures/convergence_*.png/.pdf and prints summary numbers."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = json.load(open("outputs/results/convergence.json")); Path("outputs/figures").mkdir(parents=True, exist_ok=True); S = ["unsw", "cic18", "cic17"]
def stack(src, key, field):
    runs = [v[key] for v in R.values() if v["source"] == src]; return np.array([[e[field] for e in h] for h in runs])
def band(ax, M, label):
    x = np.arange(1, M.shape[1] + 1); m = np.nanmean(M, 0); ax.plot(x, m, label=label)
    if M.shape[0] > 1: ax.fill_between(x, np.nanmin(M, 0), np.nanmax(M, 0), alpha=.2)
fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
for j, s in enumerate(S):
    band(ax[0, j], stack(s, "mlp_source_protocol", "train_loss"), "train loss"); band(ax[0, j], stack(s, "mlp_source_protocol", "val_loss"), "validation loss")
    ax[0, j].set_title(f"MLP loss, source {s}"); ax[0, j].set_xlabel("epoch"); ax[0, j].legend()
    for t in [t for t in S if t != s]:
        band(ax[1, j], stack(s, "mlp_source_protocol", f"zs_to_{t}_source"), f"to {t}, source protocol")
        band(ax[1, j], stack(s, "mlp_domain_protocol", f"zs_to_{t}_domain"), f"to {t}, per-domain")
    ax[1, j].axhline(.5, color="k", lw=.7, ls=":"); ax[1, j].set_title(f"zero-shot AUC per epoch, source {s}"); ax[1, j].set_xlabel("epoch"); ax[1, j].legend(fontsize=6)
plt.tight_layout(); [plt.savefig(f"outputs/figures/convergence_mlp.{e}", dpi=200) for e in ("png", "pdf")]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for j, s in enumerate(S):
    tr = np.array([v["xgb"]["train_logloss"] for v in R.values() if v["source"] == s]); va = np.array([v["xgb"]["val_logloss"] for v in R.values() if v["source"] == s])
    band(ax[j], tr, "train logloss"); band(ax[j], va, "validation logloss"); ax[j].set_title(f"XGBoost, source {s}"); ax[j].set_xlabel("trees"); ax[j].legend()
plt.tight_layout(); [plt.savefig(f"outputs/figures/convergence_xgb.{e}", dpi=200) for e in ("png", "pdf")]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for j, s in enumerate(S):
    for t in [t for t in S if t != s]:
        band(ax[j], stack(s, f"dann_{t}", "domain_acc"), f"domain acc (to {t})")
    ax[j].axhline(.5, color="k", lw=.7, ls=":"); ax[j].set_title(f"DANN domain-classifier accuracy, source {s}"); ax[j].set_xlabel("epoch"); ax[j].legend(fontsize=7)
plt.tight_layout(); [plt.savefig(f"outputs/figures/convergence_dann.{e}", dpi=200) for e in ("png", "pdf")]
print("MLP final epoch (mean over seeds): train loss / val loss / val AUC; best-epoch val loss; zero-shot AUC at epochs 1, 6, last")
for s in S:
    tl, vl, va = stack(s, "mlp_source_protocol", "train_loss"), stack(s, "mlp_source_protocol", "val_loss"), stack(s, "mlp_source_protocol", "val_auc")
    print(f" {s}: {tl[:, -1].mean():.4f} / {vl[:, -1].mean():.4f} / {va[:, -1].mean():.4f}; best val epoch(mean) {vl.argmin(1).mean() + 1:.1f} of {vl.shape[1]}")
    for t in [t for t in S if t != s]:
        for k, f in (("source", f"zs_to_{t}_source"), ("domain", f"zs_to_{t}_domain")):
            M = stack(s, "mlp_source_protocol" if k == "source" else "mlp_domain_protocol", f); e = [0, M.shape[1] // 2 - 1, M.shape[1] - 1]
            print(f"   to {t} [{k}]: " + "  ".join(f"ep{i+1} {M[:, i].mean():.3f}" for i in e))
print("XGBoost: validation logloss minimum at tree (mean) and zero-shot AUC at 25/100/300 trees")
for s in S:
    va = np.array([v["xgb"]["val_logloss"] for v in R.values() if v["source"] == s]); print(f" {s}: val logloss min at tree {va.argmin(1).mean() + 1:.0f}, final {va[:, -1].mean():.4f}")
    runs = [v["xgb"]["checkpoints"] for v in R.values() if v["source"] == s]
    for k in [k for k in runs[0]["300"] if k.startswith("zs_")]:
        print(f"   {k}: " + "  ".join(f"{n} trees {np.mean([r[n][k] for r in runs]):.3f}" for n in ("25", "100", "300")))
