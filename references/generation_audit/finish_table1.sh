#!/usr/bin/env bash
# Run inside tmux against the two unique generation logs from this launch.
set -euo pipefail
cd /workspace/BrainDiVE_re_vision
[[ $# == 2 ]]
launch_revision=$(git rev-parse HEAD)
for file in "$@"; do [[ -f "$file" ]]; done
while true; do
    finished=0
    for file in "$@"; do
        if [[ -s "$file.exit" ]]; then
            rc=$(cat "$file.exit")
            if [[ "$rc" != 0 ]]; then
                echo "Generation exited with status $rc. See $file" >&2
                exit 1
            fi
            finished=$((finished+1))
        fi
    done
    if [[ $finished == 2 ]]; then break; fi
    sleep 60
done
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
py=/venv/braindive/bin/python
"$py" -B -m laion_pipeline.table1_evaluation
"$py" -B -m laion_pipeline.table1_results
CUDA_VISIBLE_DEVICES='' "$py" -B -m unittest tests.test_table1_results tests.test_table1_generation tests.test_replication tests.test_candidate_audit -q

out=references/generation_audit/paper_scale
[[ ! -e "$out" && "$(git branch --show-current)" == main && "$(git rev-parse HEAD)" == "$launch_revision" ]]
git diff --quiet && git diff --cached --quiet || exit 1
stage=$(mktemp -d -p cache table1-summary.XXXXXXXX)
names=(results.md group.csv participants.csv tail_counts.csv seed_uncertainty.csv disjoint_blocks.csv sensitivity.csv)
paths=()
for name in "${names[@]}"; do
    cp -- "runs/table1_20750/evaluation/$name" "$stage/$name"
    paths+=("$out/$name")
done
mv -T -- "$stage" "$out"
git add -- "${paths[@]}"
git diff --cached --check
git commit --only -m 'Report the completed prospective Table 1 comparison' -- "${paths[@]}"
git push origin HEAD:main
