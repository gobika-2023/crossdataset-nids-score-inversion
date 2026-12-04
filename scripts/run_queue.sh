#!/bin/sh
# Runs every pending experiment one after another (GPU/CPU never shared). Safe to re-run: each script resumes.
cd ~/Documents/semantic_ids || exit 1
python -u -m scripts.run_norm_alternatives_v2 --seeds 13 17 23 31 42                > q1_norm_v2.log 2>&1
python -u -m scripts.run_norm_alternatives_v2 --seeds 13 17 23 31 42 --drop-proxy   > q2_noproxy.log 2>&1
python -u -m scripts.run_day_split --seeds 13 17 23 31 42                            > q3_daysplit.log 2>&1
python -u -m scripts.diag_domain_shift                                                > q4_diag.log 2>&1
python -u -m scripts.run_joint_weighted --seeds 13 17 23                             > q5_jointw.log 2>&1
echo QUEUE_FINISHED > queue_done.txt
