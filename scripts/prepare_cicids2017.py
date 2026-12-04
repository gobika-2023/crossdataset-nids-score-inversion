"""
Prepare CIC-IDS-2017 (GeneratedLabelledFlows) into the shared43-v2 representation.
Reuses the project's own feature builder, cleaning, 70/15/15 stratified split (seed 42), fixed log1p and
train-only StandardScaler, so it is identical in treatment to UNSW-NB15 and CSE-CIC-IDS2018.
Output: data/processed/cicids2017/{X,y}_{train,val,test}.npy, scaler.joblib, metadata.
   python -m scripts.prepare_cicids2017
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from src.data.prepare_datasets import (make_binary_label, stratified_split, save_split,
                                       _remove_invalid_cicids_semantic_rows, PROCESSED_DIR)
from src.data.semantic_features import build_cicids_features, validate_semantic_output

RAW = Path("data/raw/cicids2017")
# CIC-IDS-2017 column name -> the CSE-CIC-IDS2018 name expected by build_cicids_features
RENAME = {
    "Total Fwd Packets": "Tot Fwd Pkts", "Total Backward Packets": "Tot Bwd Pkts",
    "Total Length of Fwd Packets": "TotLen Fwd Pkts", "Total Length of Bwd Packets": "TotLen Bwd Pkts",
    "Fwd Packet Length Mean": "Fwd Pkt Len Mean", "Bwd Packet Length Mean": "Bwd Pkt Len Mean",
}
files = sorted(glob.glob(str(RAW / "*.csv")))
if not files: sys.exit(f"no CSV files in {RAW}")
frames = []
for f in files:
    df = pd.read_csv(f, encoding="latin-1", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].rename(columns=RENAME)
    df["__file"] = Path(f).name; frames.append(df); print(f"{Path(f).name}: {len(df):,} rows")
df = pd.concat(frames, ignore_index=True); del frames
print("total raw rows:", f"{len(df):,}"); print(df["Label"].astype(str).str.strip().value_counts().to_string())

lab = df["Label"].astype(str).str.strip()
blank = (df["Label"].isna() | lab.str.lower().isin(["", "nan"])).to_numpy()      # blank rows in the raw CSVs (empty Label, constant features): NOT attacks
print(f"rows with an empty/NaN Label removed: {int(blank.sum()):,}  (files: {sorted(df.loc[blank, '__file'].unique())})")
y = make_binary_label(lab); y[blank] = -1                                         # y < 0 is dropped by the keep mask below
X = build_cicids_features(df)
src = df["__file"].to_numpy(); del df
validate_semantic_output(X)
keep = y >= 0
X, y, src = X.loc[keep].reset_index(drop=True), y[keep], src[keep]
X, y, src, inv = _remove_invalid_cicids_semantic_rows(X, y, src)
print("after cleaning:", f"{len(X):,}", "attack fraction:", round(float(y.mean()), 4), "| invalid-row report:", inv)

splits = stratified_split(X, y, src)
stats = dict(source="CIC-IDS-2017 GeneratedLabelledFlows", n_rows=int(len(X)), attack_fraction=float(y.mean()),
             cleaning=inv, note="no sampling; rows with an empty Label removed; Label column stripped; latin-1 decoding")
save_split(output_dir=PROCESSED_DIR / "cicids2017", splits=splits, scaler=None, dataset_name="CIC-IDS-2017", dataset_statistics=stats)
