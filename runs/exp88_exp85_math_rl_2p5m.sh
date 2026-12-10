#!/bin/bash
#SBATCH --job-name=RN-exp88-exp85-math-2p5M
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=exp88-exp85-math-2p5M-%j.log
set -euo pipefail
experiment=88
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
[[ -f "$repo_dir/runs/exp86_87_math_refinement_common.sh" ]] || { echo "Missing shared runner" >&2; exit 1; }
if [[ ${EXP86_87_PATH_CHECK_ONLY:-0} == 1 ]]; then echo "$repo_dir"; exit 0; fi
if [[ ${EXP88_PREFLIGHT_ONLY:-0} == 1 ]]; then export EXP86_87_PREFLIGHT_ONLY=1; fi
source "$repo_dir/runs/exp86_87_math_refinement_common.sh"
