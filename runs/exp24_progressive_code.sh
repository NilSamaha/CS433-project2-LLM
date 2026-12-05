#!/bin/bash
#SBATCH --job-name=RN-exp24
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=exp24-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
mkdir -p results

python -u -m scripts.base_train \
  --depth=12 --aspect-ratio=64 --head-dim=128 \
  --max-seq-len=1024 --window-pattern=L \
  --mixture=configs/mixtures/exp20_code_heavy.json \
  --mixture-schedule=configs/curricula/exp24_progressive_code.json \
  --num-iterations=2520 --batch-size=512 --device-batch-size=32 \
  --model-tag=d12_exp24_progressive_code --run=dummy

python -u -m scripts.chat_sft \
  --source=base --model-tag=d12_exp24_progressive_code --model-step=2520 \
  --output-tag=d12_exp24_progressive_code \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --batch-size=512 --device-batch-size=32 \
  --val-every=0 --save-every=25 --run=dummy

python -u -m scripts.evaluate \
  --model=sft:d12_exp24_progressive_code --output=results/d12_exp24_progressive_code.json
