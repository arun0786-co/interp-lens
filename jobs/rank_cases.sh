#!/bin/bash
# cluster job (cpu only): single-node ablation ranking and eap on InterpBench cases.
#   ada-connect submit --push jobs/rank_cases.sh --cases 3,4,13,21,2,97 --ioi --n 200 --out results/rank_cases.json
# needs data/tracr/case_<id>.json from jobs/export_tracr.sh. uses the shared research env (torch);
# InterpBench weights download into data/hf on first use (about 45 MB with ioi).
#SBATCH --job-name=il_rank
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out

set -uo pipefail
source /home2/arun0786/envs/research/bin/activate
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"
python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
t0=$(date +%s)
python scripts/rank_cases.py "$@"
rc=$?
echo "rc $rc, wall $(( $(date +%s) - t0 )) s, done $(date)"
exit $rc
