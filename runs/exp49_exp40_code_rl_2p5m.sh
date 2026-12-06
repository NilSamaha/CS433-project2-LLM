#!/bin/bash
#SBATCH --job-name=RN-exp49
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=exp49-%j.log
set -euo pipefail
source_kind=rl
source_tag=d12_exp40_exp20_math_rl_30m
output_tag=d12_exp49_exp40_code_rl_2p5m
math_tokens=0
code_tokens=2500000
source "$(dirname "${BASH_SOURCE[0]}")/exp49_53_rl_common.sh"
