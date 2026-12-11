#!/bin/bash
#SBATCH --job-name=RN-exp92-seed123-6000-exp86-recipe
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=09:00:00
#SBATCH --output=exp92-seed123-6000-exp86-recipe-%j.log
set -euo pipefail
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
if [[ ${EXP92_PATH_CHECK_ONLY:-0} == 1 ]]; then echo "$repo_dir"; exit 0; fi
cd "$repo_dir"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
source "$repo_dir/.venv/bin/activate"
mkdir -p results
pretrain=(python -m scripts.exp92_pretraining --base-dir "$NANOCHAT_BASE_DIR")
if [[ ${EXP92_PREFLIGHT_ONLY:-0} == 1 ]]; then
    "${pretrain[@]}" preflight
    exit 0
fi
"${pretrain[@]}" start
set -o noclobber
: > results/d12_exp92_seed123_6000_base.training.log
"${pretrain[@]}" train 2>&1 | tee -a results/d12_exp92_seed123_6000_base.training.log
python -u -m scripts.evaluate --model base:d12_exp92_seed123_6000_base:6000 \
    --output results/d12_exp92_seed123_6000_base.json
"${pretrain[@]}" finish
experiment=92
EXP90_91_PREFLIGHT_ONLY=0
source "$repo_dir/runs/exp90_91_mixture_transfer_common.sh"
