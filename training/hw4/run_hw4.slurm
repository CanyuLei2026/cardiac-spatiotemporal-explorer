#!/bin/bash
#SBATCH --job-name=hw4-models
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/home/thq4up/courses/DS7400/cardiac-spatiotemporal-explorer/logs/hw4-%A_%a.out
set -euo pipefail
module purge
module load gcc/14.2.0 python/3.13.11
source /home/thq4up/courses/DS7400/.venv-hw3/bin/activate
cd /home/thq4up/courses/DS7400/cardiac-spatiotemporal-explorer
export MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp/thq4up-hw4-${SLURM_JOB_ID}}/matplotlib"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p "$MPLCONFIGDIR"
HW4_STAGE="${1:?Stage required}"
HW4_RUN="${2:?Run directory required}"
if [[ "$HW4_STAGE" == train ]]; then
    python -u -m training.hw4.experiment train --run-dir "$HW4_RUN" --index "${SLURM_ARRAY_TASK_ID:?Array index required}"
else
    python -u -m training.hw4.experiment "$HW4_STAGE" --run-dir "$HW4_RUN"
fi
