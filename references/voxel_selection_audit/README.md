# Voxel selection sensitivity audit

The audit varies the voxel set for fixed readouts. Published support M intersects finite, nonzero mean GLMsingle R² with laion-general and excludes retinotopic EVC. The released R² uses sessions containing test trials. I is the independent functional-localizer mask, and S selects voxels by training-repeat reliability. Comparisons on I ∩ M and S ∩ M retain the original support restriction. The audit does not estimate bias for a model fitted and evaluated on an independent target grid. [Frozen protocol](protocol.md)

## Results

Encoder results cover 65 runs. The summaries weight folds equally within each participant and participants equally in group means. Intervals are descriptive 95% t intervals.

Within I ∩ M, the Cluster−Random mean difference was −0.0845 for Pearson r² and −0.1156 for fixed-prediction R². Primary measured OOD H3 changed from +0.275 on M to +0.357 on the training-reliable voxels with the original cluster assignments. Paper-scale Table 1 mean directions held across mask variants. The full-fLoc comparison changes only natural-image ranks. The audit uses the same generated images throughout.

[Encoder folds](encoder_folds.csv) · [Participants](encoder_participants.csv) · [Group means and intervals](encoder_group.csv) · [Split contrasts](encoder_split_contrasts.csv)

[OPA measured H3](opa_group.csv) · [Table 1 participant contrasts](table1_participants.csv) · [Table 1 group contrasts](table1_group.csv)

[Mask coverage](coverage.csv) · [GLMsingle provenance](provenance.csv) · [OPA fold effects](opa.csv) · [Cluster stability](opa_stability.csv)

The five `sub-*_selection.npz` files store Boolean masks in C order on M ∪ I. Rows of `chosen` follow `audit.RUNS`. `model` marks checkpoint columns.

## Replay

From the repository root in braindive, reuse the existing LAION-fMRI releases, epoch-100 readouts, fold scores and caches, replication labels, and Table 1 scores. OPA inputs are in `references/opa_methods/results/` and `references/submission_audit/results/participants.csv`. The Table 1 reference is `references/generation_audit/paper_scale/participants.csv`. The replay used Python 3.12.16, laion-fmri 0.2.0, PyTorch 2.15.0, NumPy 2.5.5, pandas 3.1.1, and SciPy 1.18.1.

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

To rebuild masks and response summaries in a fresh scratch directory, run `"$audit_python" -B "$audit_work/audit.py" --workers 3`. To rebuild cached inference, run `"$audit_python" -B "$audit_work/inference.py" replication "$audit_work/replication.npz"` and the same command with `generated "$audit_work/generated.npz"`. Both inference commands use CUDA on existing images.

Private replay inputs remain local. Verify committed assets from this directory with `sha256sum -c SHA256SUMS`.

| Local archive | SHA-256 |
| --- | --- |
| `natural.csv.gz` | `40361f68760bc0f5ab2c7d7f90173bb7ed749fc4d1c72cce645895ed623b902e` |
| `replication.npz` | `d99b42567bed6df1b009db81358083599de6316fcb46288e45a2e2fe618b393d` |
| `generated.npz` | `807a2d43d3063363abab7ca3091ccd13e65f458af52dc8f97f08746ef9471e93` |
