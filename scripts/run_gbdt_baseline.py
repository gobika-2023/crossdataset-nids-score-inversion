"""Step 2: tree baseline on the same shared43 arrays, same splits.  python -m scripts.run_gbdt_baseline
pip install xgboost"""
import json, time, numpy as np, xgboost as xgb
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
out = {}
for ds in ["unsw", "cicids"]:
    d = Path("data/processed") / ds
    Xtr, ytr = np.load(d/"X_train.npy"), np.load(d/"y_train.npy")
    Xva, yva = np.load(d/"X_val.npy"),   np.load(d/"y_val.npy")
    Xte, yte = np.load(d/"X_test.npy"),  np.load(d/"y_test.npy")
    spw = float((ytr == 0).sum() / (ytr == 1).sum())
    m = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", device="cuda", scale_pos_weight=spw, eval_metric="aucpr",
                          early_stopping_rounds=30, random_state=42)
    t = time.time(); m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=50); tt = time.time() - t
    # threshold chosen on VALIDATION only
    pv = m.predict_proba(Xva)[:, 1]
    ths = np.linspace(0.05, 0.95, 91); th = float(ths[np.argmax([f1_score(yva, pv >= t_) for t_ in ths])])
    p = m.predict_proba(Xte)[:, 1]
    r = dict(threshold=th, train_seconds=tt, best_iter=int(m.best_iteration))
    for name, thr in [("test_at_0.5", 0.5), ("test_at_val_threshold", th)]:
        pr = (p >= thr).astype(int)
        r[name] = dict(accuracy=accuracy_score(yte, pr), precision=precision_score(yte, pr), recall=recall_score(yte, pr),
                       f1=f1_score(yte, pr), roc_auc=roc_auc_score(yte, p), pr_auc=average_precision_score(yte, p))
    out[ds] = r; print(ds, json.dumps(r, indent=1))
Path("outputs/results").mkdir(parents=True, exist_ok=True)
json.dump(out, open("outputs/results/xgboost_baseline.json", "w"), indent=2)
