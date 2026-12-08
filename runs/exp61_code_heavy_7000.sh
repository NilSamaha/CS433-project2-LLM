#!/bin/bash
#SBATCH --job-name=RN-exp61-codeheavy-7000
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=10:00:00
#SBATCH --output=exp61-%j.log
set -euo pipefail
pretrain_steps=7000
tag_prefix=d12_exp61_code_heavy_7000
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit this job from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
shared_runner="$repo_dir/runs/exp60_61_long_pipeline_common.sh"
[[ -f "$repo_dir/README.md" && -f "$shared_runner" ]] || {
    echo "Invalid repository or missing shared runner: $repo_dir / $shared_runner" >&2
    exit 1
}
source "$shared_runner"
