"""Move aside every saved result that used CIC-IDS-2017 (built before the blank-label fix) so nothing contaminated is reused.
For the resume-safe per-direction files (norm_alternatives_v2*, alignment_ablation, split_validation_s*, per_family) only the records whose direction
involves cic17 are removed (the unsw<->cic18 records are unaffected and are kept); a full copy is saved as <name>.contaminated.json. Every other result file that
mentions cic17 is renamed <name>.contaminated.json and must be rerun in full.
   python -m scripts.quarantine_cic17_results"""
import json, glob, shutil, re
from pathlib import Path
for f in sorted(glob.glob("outputs/results/*.json")):
    if f.endswith(".contaminated.json") or Path(f).name == "manifest.json": continue
    txt = open(f).read()
    if "cic17" not in txt and "cicids2017" not in txt: continue
    bak = f[:-5] + ".contaminated.json"
    if re.search(r"norm_alternatives_v2|alignment_ablation|split_validation_s|per_family", f):
        R = json.loads(txt); keep = [r for r in R if "cic17" not in r["direction"]]
        shutil.copy(f, bak); json.dump(keep, open(f, "w"), indent=1); print(f"{f}: kept {len(keep)} of {len(R)} records (cic17 records removed; backup {Path(bak).name})")
    else:
        shutil.move(f, bak); print(f"{f}: renamed to {Path(bak).name}  -> must be rerun in full")
