#!/bin/bash

#SBATCH --job-name=RN-exp07
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=exp07-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1

source .venv/bin/activate

mkdir -p results

echo "=== EXP07: DEPTH 14, SPECIALIZED DATA ==="

echo "=== PRETRAINING ==="

python -u -m scripts.base_train \
    --depth=14 \
    --aspect-ratio=54 \
    --head-dim=128 \
    --max-seq-len=1024 \
    --window-pattern=L \
    --mixture=configs/mixtures/exp05_specialized.json \
    --num-iterations=4432 \
    --batch-size=512 \
    --device-batch-size=32 \
    --model-tag=d14_exp07_specialized \
    --run=dummy

echo "=== SUPERVISED FINE-TUNING ==="

python -u -m scripts.chat_sft \
    --model-tag=d14_exp07_specialized \
    --output-tag=d14_exp07_specialized \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --batch-size=512 \
    --device-batch-size=32 \
    --val-every=0 \
    --save-every=25 \
    --run=dummy

echo "=== EVALUATION ==="

python -u -m scripts.evaluate \
    --model sft:d14_exp07_specialized \
    --output results/d14_exp07_specialized.json

echo "=== EXP07 COMPLETE ==="