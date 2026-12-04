"""
Attach the attack-family label to every row of the already-processed datasets, WITHOUT changing any existing array.

How: the project's own preparation code carries a `source_file` array through every filter, sample and split. We rerun that code with the raw family
label appended to `source_file` ("<file>||<family>"), write the result to a temporary folder, VERIFY that the new X_test and y_test are identical to the
existing data/processed/<dataset>/X_test.npy and y_test.npy (so the family labels are aligned with the rows used in every table), then save
data/processed/<dataset>/family_{train,val,test}.npy and delete the temporary folder. If the check fails nothing is written and the script says why.

   python -m scripts.make_family_labels --dataset cicids2017
   python -m scripts.make_family_labels --dataset unsw
   python -m scripts.make_family_labels --dataset cicids        # CSE-CIC-IDS2018: needs the raw CSVs in data/raw/cicids (symlinks are fine)
"""
import argparse, shutil, sys, glob
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=["cicids2017", "unsw", "cicids"]); a = ap.parse_args()
import src.data.prepare_datasets as P
TMP = Path("data/_family_tmp") / a.dataset; FINAL = Path("data/processed") / a.dataset
if TMP.exists(): shutil.rmtree(TMP)
def join(files, fams): return np.array([f"{x}||{y}" for x, y in zip(files, fams)], dtype=str)
def clean_label(s): return s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

if a.dataset == "cicids":                                   # CSE-CIC-IDS2018: wrap the loader, append the raw label to source_file
    orig = P.load_all_cicids
    def wrapped(*args, **kw):
        df, sf, st = orig(*args, **kw); lab = clean_label(df[P._cicids_label_column(df)]); return df, join(sf, lab.to_numpy()), st
    P.load_all_cicids = wrapped; P.prepare_cicids(output_dir=TMP)
elif a.dataset == "unsw":                                   # UNSW-NB15: capture attack_cat, replay the same validity mask, inject into the split
    state = {}; orig_build = P.build_unsw_features; orig_split = P.stratified_split
    def build(raw):
        cols = {c.lower(): c for c in raw.columns}
        if "attack_cat" not in cols: sys.exit(f"UNSW loader output has no attack_cat column; columns: {list(raw.columns)}")
        X_raw = orig_build(raw); y_raw = P.make_binary_label(raw["label"])
        Xn = X_raw[P.FEATURE_NAMES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = (y_raw >= 0) & Xn.notna().all(axis=1).to_numpy()
        fam = raw[cols["attack_cat"]].fillna("Normal").astype(str).str.strip().replace({"Backdoors": "Backdoor", "": "Normal"}).to_numpy()[valid]
        state["fam"] = fam; return X_raw
    def split(X, y, source_file):
        if "fam" not in state or len(state["fam"]) != len(source_file): sys.exit("UNSW family array does not match the cleaned rows; aborting.")
        return orig_split(X, y, join(source_file, state["fam"]))
    P.build_unsw_features = build; P.stratified_split = split; P.prepare_unsw(output_dir=TMP)
else:                                                       # CIC-IDS-2017 (same recipe as scripts/prepare_cicids2017.py)
    from src.data.semantic_features import build_cicids_features, validate_semantic_output
    RENAME = {"Total Fwd Packets": "Tot Fwd Pkts", "Total Backward Packets": "Tot Bwd Pkts", "Total Length of Fwd Packets": "TotLen Fwd Pkts",
              "Total Length of Bwd Packets": "TotLen Bwd Pkts", "Fwd Packet Length Mean": "Fwd Pkt Len Mean", "Bwd Packet Length Mean": "Bwd Pkt Len Mean"}
    files = sorted(glob.glob("data/raw/cicids2017/*.csv")); frames = []
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False); df.columns = [c.strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()].rename(columns=RENAME); df["__file"] = Path(f).name; frames.append(df)
    df = pd.concat(frames, ignore_index=True); del frames
    lab = clean_label(df["Label"]); blank = (df["Label"].isna() | lab.str.lower().isin(["", "nan"])).to_numpy(); y = P.make_binary_label(lab); y[blank] = -1; X = build_cicids_features(df); src = join(df["__file"].to_numpy(), lab.to_numpy()); del df
    validate_semantic_output(X); keep = y >= 0; X, y, src = X.loc[keep].reset_index(drop=True), y[keep], src[keep]
    X, y, src, inv = P._remove_invalid_cicids_semantic_rows(X, y, src)
    splits = P.stratified_split(X, y, src)
    P.save_split(output_dir=TMP, splits=splits, scaler=None, dataset_name="CIC-IDS-2017", dataset_statistics=dict(note="family-label rebuild"))

# ---- verification against the existing processed arrays ----
ok = True
for sp in ("train", "val", "test"):
    new_y, old_y = np.load(TMP / f"y_{sp}.npy"), np.load(FINAL / f"y_{sp}.npy")
    same_y = new_y.shape == old_y.shape and np.array_equal(new_y, old_y)
    new_X, old_X = np.load(TMP / f"X_{sp}.npy", mmap_mode="r"), np.load(FINAL / f"X_{sp}.npy", mmap_mode="r")
    same_X = new_X.shape == old_X.shape and all(np.allclose(new_X[i:i+200000], old_X[i:i+200000], atol=1e-5) for i in range(0, len(new_X), 200000)) if new_X.shape == old_X.shape else False
    print(f"{sp}: labels identical = {same_y}, features identical = {same_X}, rows = {len(old_y):,}"); ok &= bool(same_y and same_X)
if not ok:
    print("\nVERIFICATION FAILED: the rebuilt rows differ from the existing processed data (different raw files or sampling?). No family files were written. Temporary folder kept at", TMP); sys.exit(1)
for sp in ("train", "val", "test"):
    fam = np.array([s.split("||", 1)[1] for s in np.load(TMP / f"source_file_{sp}.npy")], dtype=str); np.save(FINAL / f"family_{sp}.npy", fam)
    vals, cnt = np.unique(fam, return_counts=True); print(f"family_{sp}.npy written; " + (", ".join(f"{v}={c:,}" for v, c in zip(vals, cnt)) if sp == "test" else f"{len(fam):,} rows"))
shutil.rmtree(TMP); print("VERIFIED and written; temporary folder removed. ALL DONE")
