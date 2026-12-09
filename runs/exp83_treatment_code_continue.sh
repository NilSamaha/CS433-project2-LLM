#!/bin/bash
#SBATCH --job-name=RN-exp83-treatment-code
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=exp83-treatment-code-%j.log
set -euo pipefail
candidate=Exp83Treatment
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit Exp83 from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
shared_runner="$repo_dir/runs/exp83_code_continue_common.sh"
[[ -f "$shared_runner" ]] || { echo "Missing Exp83 code continuation: $shared_runner" >&2; exit 1; }
if [[ ${EXP83_PATH_CHECK_ONLY:-0} == 1 ]]; then echo "$repo_dir"; exit 0; fi
source "$shared_runner"
