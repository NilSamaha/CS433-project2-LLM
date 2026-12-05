#!/bin/bash
#SBATCH --job-name=RN-exp28
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=exp28-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
mkdir -p results

python -u -m scripts.chat_sft \
  --source=base --model-tag=d12_exp20_code_heavy --model-step=2520 \
  --output-tag=d12_exp28_sft_random_control \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --curriculum-order=random --curriculum-seed=42 \
  --val-every=0 --save-every=25 --run=dummy

python -u -m scripts.evaluate \
  --model=sft:d12_exp28_sft_random_control --output=results/d12_exp28_sft_random_control.json
