# Threshold order and measured OPA H3

We specified this exploratory analysis after seeing primary H3 and parent-mask overlap, before calculating response contrasts with the alternative mask. Use the original ROI, eligibility rules, and primary H1–H3 family as the reference.

## Construct the alternative mask

Both masks use the 1.778-mm OPA parcel, finite nonzero R² voxel axis, and higher-visual support. Assign only voxels with encoder columns.

| Mask | Order of operations |
|---|---|
| Saved | Trilinear interpolation to the beta grid, then threshold > 2 |
| Alternative | Threshold the 1.5-mm placeVsOthers fit at > 2, then sample the binary mask on the beta grid by nearest neighbor |

Use the epoch-100 readout that defined each original partition. Fit the original two-component normalized-weight procedure to the alternative columns with the fixed initialization and restarts. Label the cluster with lower native-space centroid y as posterior. Compute labels afresh for the alternative mask. Report agreement on shared voxels and counts of voxels unique to each mask.

## Compare H3 on the same held-out betas

Use the replication-trained readout for primary OOD. Use the fold-specific readouts for fold-local OOD, Tau, and the five Cluster folds. Keep archived caption assignments, the five-image minimum per arm, and the shared and all-image scopes. Reproduce each eligible archived contrast with the original partition before interpreting the alternative, and retain missing cells.

Weight images equally within cue and people equally at the group level. A Cluster family mean requires five eligible folds per person. Report H3 for each mask and the paired difference, with descriptive two-sided 95% participant t intervals for complete five-person endpoints. Report fold signs as counts. This comparison is descriptive and uses both prespecified masks.

## Replay

Run from the repository root on the research host with the existing input files and a new output path:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' /venv/braindive/bin/python -B -m laion_pipeline.opa_threshold references/opa_threshold/replay
```

The archived effects, group summaries, and oriented partition comparisons are in `results/`. The label `primary` identifies the replication checkpoint evaluated on OOD, and `ood` identifies the fold-local checkpoint evaluated on the same stimuli. Dice and adjusted Rand in `clusters.csv` use voxels present in both parents. The output CSVs contain derived summaries that can be read without the checkpoints.
