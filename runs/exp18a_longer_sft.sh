#!/bin/bash

#SBATCH --job-name=RN-exp18a
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=exp18a-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1

source .venv/bin/activate

mkdir -p results

base_checkpoint="$NANOCHAT_BASE_DIR/base_checkpoints/d12_exp05_specialized"
for file in model_005040.pt meta_005040.json optim_005040_rank0.pt; do
    if [ ! -f "$base_checkpoint/$file" ]; then
        echo "Missing Exp05 pretrained checkpoint file: $base_checkpoint/$file" >&2
        exit 1
    fi
done

echo "=== EXP18A: FIRST FULL SFT PASS ==="

python -u -m scripts.chat_sft \
    --source=base \
    --model-tag=d12_exp05_specialized \
    --model-step=5040 \
    --output-tag=d12_exp18a_sft_pass1 \
    --load-optimizer=1 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --batch-size=512 \
    --device-batch-size=32 \
    --val-every=0 \
    --save-every=25 \
    --run=dummy

echo "=== EXP18A: SECOND FULL SFT PASS ==="

python -u -m scripts.chat_sft \
    --source=sft \
    --model-tag=d12_exp18a_sft_pass1 \
    --output-tag=d12_exp18a_longer_sft \
    --load-optimizer=1 \
    --embedding-lr=0.3 \
    --unembedding-lr=0.008 \
    --matrix-lr=0.02 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --batch-size=512 \
    --device-batch-size=32 \
    --val-every=0 \
    --save-every=25 \
    --run=dummy

echo "=== EVALUATION ==="

python -u -m scripts.evaluate \
    --model sft:d12_exp18a_longer_sft \
    --output results/d12_exp18a_longer_sft.json

echo "=== EXP18A COMPLETE ==="
