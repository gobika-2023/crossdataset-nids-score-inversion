#!/bin/bash
# Runs every sensitivity axis in priority order. Resume-safe: stop (Ctrl-C) and rerun at any time; finished fits are skipped.
cd ~/Documents/semantic_ids
for ax in rows balance unl xgb_grid mlp_grid; do
  python -m scripts.run_sensitivity --axis $ax --seeds 13 17 23 31 42 2>&1 | tee -a outputs/results/sensitivity_$ax.log
done
echo done > outputs/results/sensitivity_done.txt
