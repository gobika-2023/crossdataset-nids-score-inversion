"""
Where does CSE-CIC-IDS2018 differ? A dataset-ID classifier (XGBoost, 3-fold) separates two datasets using ONLY benign rows, then ONLY attack rows,
on per-domain-standardised features. AUC near 0.5 = same distribution, near 1.0 = very different. Also prints the features the classifier uses most.
   python -m scripts.diag_domain_shift                 # as before: each dataset in its OWN standardisation (discrete columns get dataset-specific values: an artifact)
   python -m scripts.diag_domain_shift --common        # the second dataset of each pair is mapped into the first one's standardisation, so equal raw values stay equal
   python -m scripts.diag_domain_shift --common --no-protocol   # also drop the 3 protocol indicators
"""
import sys, itertools, joblib, numpy as np, xgboost as xgb
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from src.data.semantic_features import FEATURE_NAMES
ROOT = Path("data/processed"); dirs = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and (p / "X_train.npy").exists())
def pick(pred):
    c = [x for x in dirs if pred(x.lower())]
    if len(c) != 1: raise SystemExit(f"cannot identify dataset folder among {dirs}: {c}")
    return c[0]
NAME = {"unsw": pick(lambda x: "unsw" in x), "cic18": pick(lambda x: "2018" in x or ("cicids" in x and "2017" not in x)), "cic17": pick(lambda x: "2017" in x)}
from src.data.prepare_datasets import LOG1P_FEATURES
COMMON = "--common" in sys.argv; KEEP = np.array([i for i, n in enumerate(FEATURE_NAMES) if not ("--no-protocol" in sys.argv and n in ("is_tcp", "is_udp", "is_icmp"))])
LOG1P_IDX = [FEATURE_NAMES.index(n) for n in LOG1P_FEATURES]; SC = {n: joblib.load(ROOT / f / "scaler.joblib") for n, f in NAME.items()}
def to_space(X, frm, to):      # target standardisation -> log space -> source standardisation (same mapping as the zero-shot 'source' protocol)
    Xl = SC[frm].inverse_transform(np.asarray(X, dtype=np.float64)); Xl[:, LOG1P_IDX] = np.log1p(np.maximum(np.expm1(Xl[:, LOG1P_IDX]), 0.0)); return SC[to].transform(Xl).astype(np.float32)
print("mode:", "common standardisation" if COMMON else "per-domain standardisation", "| features used:", len(KEEP))
rng = np.random.RandomState(0); D = {}
for n, f in NAME.items():
    X = np.load(ROOT / f / "X_train.npy", mmap_mode="r"); y = np.load(ROOT / f / "y_train.npy")
    D[n] = (X, y)
def rows(n, cls, m=30000):
    X, y = D[n]; idx = np.where(y == cls)[0]; idx = np.sort(rng.choice(idx, min(m, len(idx)), replace=False)); return np.asarray(X[idx])
print("dataset-ID classifier AUC (0.5 = indistinguishable, 1.0 = trivially different)")
print(f"{'pair':12}{'benign only':>14}{'attack only':>14}   top features (benign / attack)")
for p, q in itertools.combinations(NAME, 2):
    out = []; tops = []
    for cls in (0, 1):
        A, B = rows(p, cls), rows(q, cls); B = to_space(B, q, p) if COMMON else B; X = np.vstack([A, B])[:, KEEP]; y = np.r_[np.zeros(len(A)), np.ones(len(B))]; pr = np.zeros(len(y)); imp = np.zeros(len(KEEP))
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=0).split(X, y):
            m = xgb.XGBClassifier(n_estimators=150, max_depth=5, tree_method="hist", n_jobs=-1, verbosity=0).fit(X[tr], y[tr]); pr[te] = m.predict_proba(X[te])[:, 1]; imp += m.feature_importances_
        out.append(roc_auc_score(y, pr)); tops.append(", ".join(FEATURE_NAMES[KEEP[j]] for j in np.argsort(-imp)[:4]))
    print(f"{p+'~'+q:12}{out[0]:>14.3f}{out[1]:>14.3f}   {tops[0]}  /  {tops[1]}")
