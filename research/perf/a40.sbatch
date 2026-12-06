#!/usr/bin/env bash
#SBATCH --job-name=braindive-bench
#SBATCH --partition=burst
#SBATCH --account=nklab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a40:3
#SBATCH --cpus-per-task=6
#SBATCH --mem=56G
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
root=${BRAINDIVE_RESEARCH_ROOT:?"Submit with BRAINDIVE_RESEARCH_ROOT set to the repository research directory"}
source "$root/site-env"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BRAINDIVE_PROFILE=research
run=$(mktemp -d "$bd_workspace/logs/a40-${SLURM_JOB_ID}.XXXXXXXX")
echo "$run"
"$root/perf/python" "$root/perf/telemetry.py" monitor "$run" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$root/perf/python" "$root/perf/benchmark.py" --output "$run"
kill "$monitor"
wait "$monitor" || true
trap - EXIT
"$root/perf/python" "$root/perf/telemetry.py" report "$run" > "$run/summary.tmp"
mv -T "$run/summary.tmp" "$run/summary.json"
cat "$run/summary.json"
