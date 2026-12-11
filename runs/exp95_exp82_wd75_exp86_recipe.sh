#!/bin/bash
#SBATCH --job-name=RN-exp95-exp82-SFT-wd75-m30-c2p5-m2p5
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=exp95-exp82-SFT-wd75-%j.log
set -euo pipefail
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
experiment=95
source "$repo_dir/runs/exp90_91_mixture_transfer_common.sh"
