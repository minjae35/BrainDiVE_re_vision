# Voxel selection audit

[Protocol](protocol.md) defines the exploratory analysis. The published checkpoint support is denoted by M, the independent functional-localizer masks by I, and the repeat-reliable masks selected from each training split by S. Analyses on I ∩ M or S ∩ M use existing checkpoint columns and inherit the original support restriction. The full-fLoc Table 1 comparison changes the natural-image ranking only.

| Final result | Contents |
| --- | --- |
| `encoder_folds.csv` | 65 runs, with original and training-reliable scores and voxel counts by ROI |
| `encoder_participants.csv` | Equal-weight fold averages within each participant |
| `encoder_group.csv` | Equal-weight participant averages and descriptive 95% t intervals |
| `encoder_split_contrasts.csv` | Within-participant differences from Random |
| `opa_group.csv` | H3 participant effects, eligibility counts, and group summaries |
| `table1_participants.csv` | CoCa accuracy contrasts by participant, target, and ranking rule |
| `table1_group.csv` | Participant-level summaries of the Table 1 contrasts |

`coverage.csv` and `provenance.csv` document mask coverage and the released GLMsingle inputs. `opa.csv` and `opa_stability.csv` document fold-level effects and voxel clustering. The five `sub-*_selection.npz` files contain Boolean masks on the M ∪ I grid in C order. The rows of `chosen` follow `audit.RUNS`. `model` identifies the positions represented in the frozen readouts.

## Replay

Run from the repository root in the existing `braindive` environment. The final replay used Python 3.12.16, `laion-fmri` 0.2.0, PyTorch 2.15.0, NumPy 2.5.5, pandas 3.1.1, and SciPy 1.18.1.

The analysis uses the released LAION-fMRI volumes, metadata and stimuli, the frozen epoch-100 readouts, per-voxel Generalization evaluations and split caches, the replication targets and natural-image labels, and the Table 1 scored images index. The archived run and cache paths follow the existing pipeline configuration. OPA labels and baselines come from `references/opa_methods/results/` and `references/submission_audit/results/participants.csv`. The Table 1 baseline is `references/generation_audit/paper_scale/participants.csv`.

```bash
audit_src=references/voxel_selection_audit
audit_work=$(mktemp -d "$PWD/references/.voxel-audit.XXXXXX")
audit_python=/venv/braindive/bin/python
cp "$audit_src"/{audit,inference,summarize}.py "$audit_work/"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Reuse archived intermediates if available.
cp "$audit_src"/{opa.csv,sub-*_selection.npz} "$audit_work/"
cp /path/to/archived/natural.csv.gz "$audit_work/"

OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$audit_python" -B "$audit_work/summarize.py" \
  /path/to/archived/replication.npz /path/to/archived/generated.npz
```

To reconstruct the intermediates, use a fresh scratch directory with the three scripts copied as above. Run `"$audit_python" -B "$audit_work/audit.py" --workers 3` to calculate the masks, OPA fold statistics, and natural-image scores from the released betas. If the frozen inference archives are unavailable, run `"$audit_python" -B "$audit_work/inference.py" replication "$audit_work/replication.npz"` and the same command with `generated "$audit_work/generated.npz"`. These two commands use CUDA for inference on existing stimuli and PNGs. Use the resulting archives as the inputs to `summarize.py`.

The individual natural-image response scores, inference archives, raw data, model weights, and PNGs stay outside Git. The SHA-256 digests below identify the exact archived intermediates used in this audit. Check the committed files from this directory with `sha256sum -c SHA256SUMS`.

| Local archive | SHA-256 |
| --- | --- |
| `natural.csv.gz` | `40361f68760bc0f5ab2c7d7f90173bb7ed749fc4d1c72cce645895ed623b902e` |
| `replication.npz` | `d99b42567bed6df1b009db81358083599de6316fcb46288e45a2e2fe618b393d` |
| `generated.npz` | `807a2d43d3063363abab7ca3091ccd13e65f458af52dc8f97f08746ef9471e93` |
