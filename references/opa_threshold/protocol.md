# Threshold order and measured OPA H3

Exploratory sensitivity analysis specified after the primary H3 and parent-mask overlap were known, before calculating alternative-mask response contrasts. The original ROI, eligibility rules and primary H1–H3 family remain fixed.

1. Hold the 1.778-mm OPA parcel, finite nonzero R² voxel axis and higher-visual support fixed. Compare the saved mask (>2 after trilinear interpolation) with the mask obtained by applying >2 on the 1.5-mm placeVsOthers fit, then nearest-neighbor sampling the binary mask on the beta grid. Only encoder columns can be assigned.
2. Use the same epoch-100 readout that defined each original partition. Run the original two-component normalized-weight procedure on the alternative columns with its fixed initialization and restarts. Assign posterior by lower native-space centroid y. Do not choose labels from responses. Report agreement on shared voxels separately from changes in membership, including the numbers of old-only and new-only voxels. Do not assign unchanged labels by assumption.
3. On the same cached held-out measured betas, compare both masks on primary OOD (replication-trained readout), fold-local OOD, Tau and the five Cluster folds (fold-specific readouts). Keep archived caption assignments, minimum five images per arm and shared/all scopes. Reproduce each eligible archived contrast with the original partition before interpreting the alternative. Preserve all missing cells. Use equal image weighting within cue, equal participant weighting, and require five eligible folds per person for a Cluster family mean.
4. Report original and alternative H3 and their paired difference. Use descriptive two-sided 95% participant t intervals at complete five-person endpoints. Treat fold signs as descriptive counts. No new hypothesis-testing family or mask selection.

Run from the repository root on the research host with the existing input files and a new output path:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' /venv/braindive/bin/python -B -m laion_pipeline.opa_threshold references/opa_threshold/replay
```

The archived effects, group summaries and oriented partition comparisons are in `results/`. The label `primary` identifies the replication checkpoint evaluated on OOD. The label `ood` identifies the separate fold-local checkpoint evaluated on the same stimuli. Dice and adjusted Rand in `clusters.csv` use only voxels present in both parents. The published masks are preserved. The output CSVs contain derived summaries and can be inspected without access to the checkpoints.
