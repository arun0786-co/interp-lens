#!/bin/bash
# cluster job (cpu only): set up a small tracr env and export the tracr case vocabularies and datasets.
#   ada-connect submit --push jobs/export_tracr.sh 3,4,13,21,2,97 200   (from the repo dir)
#   ada-connect submit --push jobs/export_tracr.sh 13 200 8c785c4       (case code from another InterpBench commit)
# writes data/tracr/case_<id>.json in the remote project; nothing here is committed.
# InterpBench and tracr are pinned to the commits read for scripts/export_tracr.py. an optional
# third argument exports with the case code of another InterpBench commit (a git worktree under
# data/ext/InterpBench_<commit>); an older export of the same case is renamed, not deleted.
#SBATCH --job-name=il_export
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out

set -euo pipefail
CASES="${1:-3,4,13,21,2,97}"
N="${2:-200}"
IB_COMMIT=220791e4a9cd29957ed5edfa445e7c09152d7298
CASE_COMMIT="${3:-}"
TRACR_COMMIT=98f4910e3966805c83d80eb087c7a4e3328171c6
UV=/home2/arun0786/.local/bin/uv
ENV=data/envs/tracr
export PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"

mkdir -p data/ext
if [ ! -d data/ext/InterpBench/.git ]; then
    git clone -q https://github.com/FlyingPumba/InterpBench.git data/ext/InterpBench
fi
git -C data/ext/InterpBench checkout -q "$IB_COMMIT"
if [ ! -d data/ext/tracr/.git ]; then
    git clone -q https://github.com/FlyingPumba/tracr.git data/ext/tracr
fi
git -C data/ext/tracr checkout -q "$TRACR_COMMIT"

if [ ! -x "$ENV/bin/python" ]; then
    "$UV" venv -q --python 3.11 "$ENV"
    "$UV" pip install -q --python "$ENV/bin/python" "jax[cpu]<0.5" "dm-haiku<0.0.14" "chex<0.1.88" einops networkx "numpy<2" typing_extensions
    "$UV" pip install -q --python "$ENV/bin/python" --no-deps -e data/ext/tracr
fi
"$ENV/bin/python" -c "import jax, haiku, tracr; print('jax', jax.__version__, 'haiku', haiku.__version__)"

IB=data/ext/InterpBench
if [ -n "$CASE_COMMIT" ]; then
    IB=data/ext/InterpBench_$CASE_COMMIT
    [ -d "$IB" ] || git -C data/ext/InterpBench worktree add -q --detach "../InterpBench_$CASE_COMMIT" "$CASE_COMMIT"
    git -C "$IB" log -1 --format="case code from %H %ad %s"
fi
t0=$(date +%s)
"$ENV/bin/python" scripts/export_tracr.py --ib "$IB" --cases "$CASES" --n "$N"
echo "export wall $(( $(date +%s) - t0 )) s, done $(date)"
