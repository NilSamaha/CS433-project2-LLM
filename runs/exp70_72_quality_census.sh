#!/bin/bash
#SBATCH --job-name=RN-exp70-72-census
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=exp70-72-census-%j.log

set -euo pipefail

repo_dir="${SLURM_SUBMIT_DIR:-$HOME/projects/CS433-project2-LLM}"
[[ -f "$repo_dir/scripts/pretrain_quality_diagnostic.py" ]] || { echo "Missing diagnostic in $repo_dir" >&2; exit 1; }
cd "$repo_dir"
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
for source in finemath codeparrot; do
    [[ -s "$NANOCHAT_BASE_DIR/data/$source/manifest.json" ]] || { echo "Missing $source manifest" >&2; exit 1; }
    compgen -G "$NANOCHAT_BASE_DIR/data/$source/train/*.parquet" >/dev/null || { echo "Missing $source train shards" >&2; exit 1; }
done
[[ -s "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]] || { echo "Missing fixed tokenizer" >&2; exit 1; }

report=results/exp70_72_pretrain_quality_census.json
[[ ! -e "$report" ]] || { echo "Refusing to overwrite $report" >&2; exit 1; }
python -u -m scripts.pretrain_quality_diagnostic --base-dir "$NANOCHAT_BASE_DIR" --output "$report" --sample-size 4096 --seed 433
echo "Completed read-only training-data diagnostic: $repo_dir/$report"
