#!/bin/bash

#SBATCH --job-name=RN-exp18d
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=exp18d-%j.log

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

echo "=== EXP18D: PYTHON-ASSISTED MATH SFT ==="

python -u -m scripts.chat_sft \
    --source=base \
    --model-tag=d12_exp05_specialized \
    --model-step=5040 \
    --output-tag=d12_exp18d_python_math \
    --load-optimizer=1 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:8,smoltalk:1" \
    --num-iterations=85 \
    --batch-size=512 \
    --device-batch-size=32 \
    --val-every=0 \
    --save-every=25 \
    --run=dummy

echo "=== EVALUATION ==="

python -u -m scripts.evaluate \
    --model sft:d12_exp18d_python_math \
    --output results/d12_exp18d_python_math.json

echo "=== EXP18D COMPLETE ==="
