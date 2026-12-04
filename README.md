# Protocol-Aware Evaluation of Cross-Dataset NIDS and Score Inversion

Code for the ICCIDS 2027 paper "Protocol-Aware Evaluation of Cross-Dataset Network Intrusion Detection and Score Inversion Under Label-Free Feature Alignment".

## Setup
    pip install -r requirements.txt

Datasets (CIC-IDS2017, UNSW-NB15, CIC-DDoS2019) are not included. Download them from their original sources and place them under `data/`.

## Checks and experiments
    python scripts/verify_data.py          # splits, train-only scaling, finite values, hashes
    bash scripts/reproduce.sh              # main experiments
    python -m scripts.run_extra_checks margin
    python -m scripts.run_extra_checks partial --seeds 13 17 23 31 42
    python -m scripts.run_extra_checks epochs --seeds 13 17 42 --epoch-list 1 3 12 30
    python -m scripts.run_extra_checks share --seeds 13 17 42 --shares -1 0.10 0.50

Seeds, versions and hashes are recorded with each result file. Released under the MIT license.
