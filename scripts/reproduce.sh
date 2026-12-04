#!/bin/bash
# End-to-end reproduction of every number, table and figure in the paper.
#   scripts/reproduce.sh prepare     build data/processed/* from the raw downloads (needs data/raw/{unsw,cicids,cicids2017}, see README)
#   scripts/reproduce.sh verify      check splits, scaler and row counts against the paper (fast)
#   scripts/reproduce.sh run         run all experiments (long; each script resumes, so it is safe to stop and restart)
#   scripts/reproduce.sh report      statistics, tables, figures and manifest from the saved JSON results (fast)
#   scripts/reproduce.sh all         prepare, verify, run, report
set -e
cd "$(dirname "$0")/.."
SEEDS="13 17 23 31 42"
stage_prepare() {
  python -m src.data.prepare_datasets --dataset both      # UNSW-NB15 and CSE-CIC-IDS2018 (shared43-v2, 70/15/15 stratified, seed 42)
  python -m scripts.prepare_cicids2017                    # CIC-IDS-2017 from data/raw/cicids2017/*.csv
}
stage_verify() { python -m scripts.verify_data; }
stage_run() {
  python -u -m scripts.run_three_dataset --seeds $SEEDS                        # source-scaler zero-shot / target_only / joint, 6 directions
  python -u -m scripts.run_three_dataset_v2 --norm domain --seeds $SEEDS     # same with per-domain standardisation
  python -u -m scripts.run_norm_alternatives_v2 --seeds $SEEDS                # source/domain/coral/rank/dann, TPR@FPR, bootstrap CIs
  python -u -m scripts.run_norm_alternatives_v2 --seeds $SEEDS --drop-proxy   # nine proxy-derived UNSW features removed
  python -u -m scripts.run_norm_alternatives_v2 --seeds $SEEDS --drop-protocol   # protocol indicators removed (per-domain z-scoring distorts 0/1 columns)
  python -u -m scripts.run_loo_invariant --seeds $SEEDS                       # leave-one-dataset-out
  python -u -m scripts.run_day_split --seeds $SEEDS                           # Monday-Wednesday train, Thursday-Friday test
  python -u -m scripts.diag_domain_shift                                      # dataset-identity classifier, per-domain standardisation
  python -u -m scripts.diag_domain_shift --common --no-protocol               # same, in a common standardisation without protocol indicators
  python -u -m scripts.run_joint_weighted --seeds $SEEDS                     # up-weighted joint training (5 seeds)
  python -u -m scripts.run_label_budget_heldout --seeds $SEEDS                # label budget with held-out capture files (no same-capture leakage)
  python -u -m scripts.run_baselines --axis all --seeds $SEEDS                # logistic regression, DANN grid, supervised ceiling
  python -u -m scripts.run_sensitivity --axis all --seeds $SEEDS              # sensitivity grids (longest stage)
}
stage_report() {
  mkdir -p outputs/results
  {
    python -m scripts.summarize_three_dataset
    python -m scripts.summarize_three_dataset outputs/results/three_dataset_domain.json
    python -m scripts.summarize_norm_alternatives_v2
    python -m scripts.summarize_norm_alternatives_v2 outputs/results/norm_alternatives_v2_noproxy.json
    python -m scripts.summarize_norm_alternatives_v2 outputs/results/norm_alternatives_v2_noprotocol.json
    python -m scripts.stats_holm
    python -m scripts.stats_holm outputs/results/norm_alternatives_v2_noproxy.json
    python -m scripts.summarize_loo_invariant
    python -m scripts.summarize_joint_weighted
    python -m scripts.summarize_baselines
    python -m scripts.summarize_label_budget_heldout
    python -m scripts.summarize_sensitivity
  } 2>&1 | tee outputs/results/report.txt
  python -m scripts.make_figures                          # outputs/figures/fig1_zero_shot_heatmap.*, fig2_label_budget.*
  python -m scripts.make_manifest                         # versions, seeds, hashes -> outputs/results/manifest.json
}
case "${1:-all}" in
  prepare) stage_prepare ;; verify) stage_verify ;; run) stage_run ;; report) stage_report ;;
  all) stage_prepare; stage_verify; stage_run; stage_report ;;
  *) echo "usage: $0 {prepare|verify|run|report|all}"; exit 1 ;;
esac
