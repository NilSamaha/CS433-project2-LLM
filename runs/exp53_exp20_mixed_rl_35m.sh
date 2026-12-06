#!/bin/bash
#SBATCH --job-name=RN-exp53
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=exp53-%j.log
set -euo pipefail
source_kind=sft
source_tag=d12_exp20_code_heavy
output_tag=d12_exp53_exp20_mixed_rl_35m
math_tokens=30000000
code_tokens=5000000
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit this job from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
shared_runner="$repo_dir/runs/exp49_53_rl_common.sh"
[[ -f "$repo_dir/README.md" && -f "$shared_runner" ]] || {
    echo "Invalid repository or missing shared runner: $repo_dir / $shared_runner" >&2
    exit 1
}
source "$shared_runner"
