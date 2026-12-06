#!/bin/bash
# cluster job (cpu only): diagnose one tracr case's accuracy against its export.
#   ada-connect submit --push jobs/check_case.sh --case 13
#SBATCH --job-name=il_check
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out

set -uo pipefail
source /home2/arun0786/envs/research/bin/activate
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"
python scripts/check_case.py "$@"
echo "rc $?, done $(date)"
