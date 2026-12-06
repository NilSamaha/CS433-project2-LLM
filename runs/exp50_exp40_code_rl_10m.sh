#!/bin/bash
#SBATCH --job-name=RN-exp50
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=exp50-%j.log
set -euo pipefail
source_kind=rl
source_tag=d12_exp40_exp20_math_rl_30m
output_tag=d12_exp50_exp40_code_rl_10m
math_tokens=0
code_tokens=10000000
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
