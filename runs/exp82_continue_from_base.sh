#!/bin/bash
# Continue job 5244325's completed base; never rerun pretraining or base evaluation.
#SBATCH --job-name=RN-exp82-continue
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=exp82-continue-%j.log
set -euo pipefail
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit Exp82 continuation from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
[[ -f "$repo_dir/README.md" && -f "$repo_dir/runs/exp82_exp69_seed_replication.sh" ]] || {
    echo "Invalid Exp82 repository/shared runner: $repo_dir" >&2; exit 1;
}
exec bash "$repo_dir/runs/exp82_exp69_seed_replication.sh" --continue-from-base
