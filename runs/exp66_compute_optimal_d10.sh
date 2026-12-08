#!/bin/bash
#SBATCH --job-name=RN-exp66-compute-d10
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=10:00:00
#SBATCH --output=exp66-%j.log
set -euo pipefail
depth=10
width=640
pretrain_steps=7894
tag_prefix=d10_exp66_code_heavy_compute_matched
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit this job from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
shared_runner="$repo_dir/runs/exp65_66_pipeline_common.sh"
[[ -f "$repo_dir/README.md" && -f "$shared_runner" ]] || {
    echo "Invalid repository or missing shared runner: $repo_dir / $shared_runner" >&2
    exit 1
}
source "$shared_runner"
