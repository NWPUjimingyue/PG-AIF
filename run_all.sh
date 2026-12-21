#!/bin/sh
# Rebuilds every result of the manuscript from scratch (about 30 min on two CPU cores).
set -e
cd "$(dirname "$0")/scripts"
python s01_make_pool.py
python s02_isolation_detection.py
python s03_ablation_withdrawal_online.py
python s03b_seed_variants.py
python s04_theory_checks.py
python s05_false_alarms_timing.py
python s06_figures.py
