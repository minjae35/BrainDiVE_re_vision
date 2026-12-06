#!/bin/bash
#SBATCH --job-name=braindive-forward
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
set -eu
root=${BRAINDIVE_RESEARCH_ROOT:?"Submit with BRAINDIVE_RESEARCH_ROOT set to the repository research directory"}
source "$root/site-env"
"$root/axon-python" "$root/model_preflight.py" --cuda
