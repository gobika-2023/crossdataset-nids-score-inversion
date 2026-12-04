"""Helpers for the per-family analysis: coarse family names and one-vs-benign metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

def coarse(label: str) -> str:
    s = str(label).lower().strip()
    if s in ("benign", "normal"): return "Benign"
    if "web attack" in s or "xss" in s or "sql" in s or "brute force -" in s: return "WebAttack"
    if "patator" in s or "bruteforce" in s or "brute force" in s: return "BruteForce"
    if "ddos" in s or "dos" in s: return "DoS"
    if "bot" in s: return "Bot"
    if "infil" in s: return "Infiltration"
    if "portscan" in s or "recon" in s: return "Recon"
    if "heartbleed" in s: return "Heartbleed"
    for k in ("generic", "exploits", "fuzzers", "analysis", "backdoor", "shellcode", "worms"):
        if k in s: return k.capitalize()
    return "Other:" + str(label)

def family_metrics(y, p, fam, min_pos=100):
    """One-vs-benign AUC and TPR at 1% FPR for every attack family with >= min_pos test flows. y: 0/1, fam: coarse family per row."""
    neg = np.flatnonzero(y == 0); out = {}
    for f in sorted(set(fam[y == 1])):
        pos = np.flatnonzero((y == 1) & (fam == f))
        if len(pos) < min_pos: continue
        idx = np.concatenate([neg, pos]); yy = np.r_[np.zeros(len(neg)), np.ones(len(pos))]; pp = p[idx]
        fpr, tpr, _ = roc_curve(yy, pp)
        out[f] = dict(n=int(len(pos)), auc=float(roc_auc_score(yy, pp)), tpr_fpr1=float(np.interp(0.01, fpr, tpr)))
    return out
