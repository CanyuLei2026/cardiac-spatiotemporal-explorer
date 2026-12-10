#!/bin/bash
set -euo pipefail
cd /home/thq4up/courses/DS7400/cardiac-spatiotemporal-explorer
module purge
module load gcc/14.2.0 python/3.13.11
source /home/thq4up/courses/DS7400/.venv-hw3/bin/activate
mkdir -p logs
HW4_RUN="artifacts_hw4/followup-$(date -u +%Y%m%dT%H%M%SZ)"
python -m training.hw4.followup prepare --parent artifacts_hw4/run-20261207T174711Z --run-dir "$HW4_RUN"
HW4_TRAIN=$(sbatch --parsable --job-name=hw4-tune --array=0-3 training/hw4/run_hw4.slurm train "$HW4_RUN")
HW4_REPORT=$(sbatch --parsable --job-name=hw4-val-report --partition=standard --cpus-per-task=1 --mem=1G --time=00:05:00 --dependency="afterok:${HW4_TRAIN}" --output="logs/hw4-val-report-%j.out" --wrap="/usr/bin/python3 -m training.hw4.followup compare --run-dir $HW4_RUN")
printf 'RUN=%s\nTRAIN=%s\nVALIDATION_REPORT=%s\n' "$HW4_RUN" "$HW4_TRAIN" "$HW4_REPORT"
