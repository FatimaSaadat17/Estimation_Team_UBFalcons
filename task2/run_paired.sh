#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/week1_baseline:$PWD/task3_cone_association:$PWD/task2:${PYTHONPATH:-}"
T=task1_motion_validation
R=task2/results/fatima
python "$T/run_task1.py" generate
python "$T/run_task1.py" reference
python task2/export_task1.py
python "$T/run_task1.py" evaluate --ekf-dir "$T/data/reference" --ekf-label 'Week 1 EKF-SLAM' --out "$R/reference"
python "$T/run_task1.py" evaluate --ekf-dir "$R/poses" --ekf-label 'Fateen Task 2 EKF' --out "$R/comparison"
cat "$R/comparison/summary.csv"
