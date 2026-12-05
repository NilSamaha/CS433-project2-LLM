#!/bin/bash

#SBATCH --job-name=RN-exp19c
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=exp19c-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1

source .venv/bin/activate

mkdir -p results

checkpoint_dir="$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12_exp05_specialized"
for file in model_000085.pt meta_000085.json; do
    if [ ! -f "$checkpoint_dir/$file" ]; then
        echo "Missing Exp05 final SFT checkpoint file: $checkpoint_dir/$file" >&2
        exit 1
    fi
done

# Diagnostic solver settings; official submissions use the fixed greedy configuration.
python -u -m scripts.evaluate \
    --model sft:d12_exp05_specialized:85 \
    --config configs/inference/exp19c_samples16_t07.json \
    --output results/d12_exp19c_samples16_t07.json

echo "=== EXP19C COMPLETE ==="
