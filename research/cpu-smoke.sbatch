#!/bin/bash
#SBATCH --job-name=braindive-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -eu
root=${BRAINDIVE_RESEARCH_ROOT:?"Submit with BRAINDIVE_RESEARCH_ROOT set to the repository research directory"}
source "$root/site-env"
"$root/axon-python" "$root/smoke.py"
