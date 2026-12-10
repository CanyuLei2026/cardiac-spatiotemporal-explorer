#!/bin/bash
set -euo pipefail
cd /home/thq4up/courses/DS7400/cardiac-spatiotemporal-explorer
mkdir -p logs
HW4_RUN="artifacts_hw4/run-$(date -u +%Y%m%dT%H%M%SZ)"
HW4_PREP=$(sbatch --parsable --job-name=hw4-prepare --time=00:20:00 training/hw4/run_hw4.slurm prepare "$HW4_RUN")
HW4_TRAIN=$(sbatch --parsable --job-name=hw4-train --array=0-3 --dependency="afterok:${HW4_PREP}" training/hw4/run_hw4.slurm train "$HW4_RUN")
HW4_TEST=$(sbatch --parsable --job-name=hw4-test --time=00:40:00 --dependency="afterok:${HW4_TRAIN}" training/hw4/run_hw4.slurm evaluate "$HW4_RUN")
printf 'RUN=%s\nPREPARE=%s\nTRAIN=%s\nTEST=%s\n' "$HW4_RUN" "$HW4_PREP" "$HW4_TRAIN" "$HW4_TEST"
