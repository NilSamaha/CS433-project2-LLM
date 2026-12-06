#!/bin/bash
#SBATCH --job-name=RN-exp52
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=exp52-%j.log
set -euo pipefail
source_kind=rl
source_tag=d12_exp46_exp40_code_rl_5m
output_tag=d12_exp52_exp46_math_rl_5m
math_tokens=5000000
code_tokens=0
source "$(dirname "${BASH_SOURCE[0]}")/exp49_53_rl_common.sh"
