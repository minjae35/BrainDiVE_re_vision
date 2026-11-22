# Voxel selection sensitivity audit

The published voxel set uses mean GLMsingle R² from sessions containing test trials. This audit tests how the results change when we average the existing readouts over different voxel sets. It does not estimate bias from training and testing on a fully independent voxel grid; that would require a separate model fit. [Frozen protocol](protocol.md)

## Voxel sets

| Set | Definition |
|---|---|
| M | Published support, intersecting finite, nonzero mean GLMsingle R² with laion-general and excluding retinotopic EVC |
| I | Independent functional-localizer mask |
| S | Split-specific selection by training-repeat reliability |

Both I ∩ M and S ∩ M are subsets of the published support. They measure sensitivity within already fitted encoder columns. [Mask coverage](coverage.csv) · [GLMsingle provenance](provenance.csv)

## Encoder scores

The encoder audit covers 65 runs. Group summaries weight folds equally within participant and participants equally. Intervals are descriptive 95% t intervals. On I ∩ M, Cluster minus Random was −0.0845 for Pearson r² and −0.1156 for fixed-prediction R².

[Encoder folds](encoder_folds.csv) · [Participants](encoder_participants.csv) · [Group means and intervals](encoder_group.csv) · [Split contrasts](encoder_split_contrasts.csv)

## Measured OPA and Table 1

Primary measured OOD H3 rose from +0.275 on M to +0.357 on training-reliable voxels with the original cluster assignments. [OPA measured H3](opa_group.csv) · [OPA fold effects](opa.csv) · [Cluster stability](opa_stability.csv)

Paper-scale Table 1 mean directions held across mask variants. The full-fLoc comparison reranked the natural images alone. All comparisons used the same generated images. [Table 1 participant contrasts](table1_participants.csv) · [Table 1 group contrasts](table1_group.csv)

## Saved masks

The five `sub-*_selection.npz` files store Boolean masks in C order on M ∪ I. The rows of `chosen` follow `audit.RUNS`, and `model` marks checkpoint columns.

## Replay

Run from the repository root in braindive with the existing LAION-fMRI releases, epoch-100 readouts, fold scores and caches, replication labels, and Table 1 scores. Use the OPA inputs in `references/opa_methods/results/` and `references/submission_audit/results/participants.csv`, and the Table 1 reference in `references/generation_audit/paper_scale/participants.csv`.

The archived replay used Python 3.12.16, laion-fmri 0.2.0, PyTorch 2.15.0, NumPy 2.5.5, pandas 3.1.1, and SciPy 1.18.1.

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

To rebuild the masks and response summaries in a fresh scratch directory, run the audit below using the variables from the setup above. The two inference commands use CUDA on existing images.

```bash
"$audit_python" -B "$audit_work/audit.py" --workers 3
"$audit_python" -B "$audit_work/inference.py" replication "$audit_work/replication.npz"
"$audit_python" -B "$audit_work/inference.py" generated "$audit_work/generated.npz"
```

Verify committed assets from this directory with `sha256sum -c SHA256SUMS`. The private replay inputs are local archives.

| Local archive | SHA-256 |
| --- | --- |
| `natural.csv.gz` | `40361f68760bc0f5ab2c7d7f90173bb7ed749fc4d1c72cce645895ed623b902e` |
| `replication.npz` | `d99b42567bed6df1b009db81358083599de6316fcb46288e45a2e2fe618b393d` |
| `generated.npz` | `807a2d43d3063363abab7ca3091ccd13e65f458af52dc8f97f08746ef9471e93` |
