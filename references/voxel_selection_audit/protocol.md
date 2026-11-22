# Voxel selection sensitivity of the frozen BrainDiVE readouts

We fixed this exploratory protocol after the prior audit and before computing alternative scores. It measures coverage in independent localizers and sensitivity to the voxel set used to average existing outputs. Use the archived readouts, labels, caption rules, images, and original analyses. The five participants are the sampling units. Estimating bias on an independent target grid would require fitting and evaluating a model on that grid.

## Fixed voxel sets

### Published support (M)

On the T1w 1.778-mm beta grid, intersect finite, nonzero released mean GLMsingle R² with the released laion-general parcel and exclude retinotopic EVC. Reproduce the existing column order and original ROI assignments. Inspect each released R2mean sidecar and count per-fold test trials in its listed source sessions. Recompute finite, nonzero support using only the 30 main sessions as a provenance check. Both definitions include test trials.

### Independent fLoc regions (I)

Use the released Face, Place, Body, Character, FFA, OFA, OPA, PPA, MPA, EBA, FBA, VWFA1 and VWFA2 parcels with their original 1.778-mm category contrasts at z > 2. FFA is FFA1 ∪ FFA2. Keep the independently defined EVC exclusion. I uses the published localizer values and grid, independently of laion-general and aggregate GLMsingle R². The broad visual mask is the union of the four category masks.

Report I, the subset I ∩ M available to the existing readouts, and the reasons for voxel exclusions. The original thresholded category targets equal I ∩ M and provide an identity check.

### Training-repeat reliability (S)

1. In each run, z-score each session using its training trials.
2. For each training image, alternate chronological trials into two halves and average each half. Across images with both halves, compute voxel-wise Pearson r.
3. Keep r ≥ .20 with at least 30 paired finite image responses and nondegenerate training-session scale. Apply this rule on M ∪ I and report coverage before and after intersecting with M.

Compute effects on M and on each original category or parcel ROI within M, with and without the S restriction. Selection uses training betas from the released single-trial estimates. GLMsingle's nuisance, HRF, and ridge fits can couple trials upstream, and S ∩ M still inherits the published support.

## Encoder scores

Use voxel-wise Pearson r² and 1 − SSE/SST for fixed predictions. Verify generalization vectors against the saved folds and run inference again on the 641 shared test images for each replication readout. Archive ROI and participant summaries for all 65 runs, weighting folds equally within participant and participants equally.

Compare split effects within fixed fLoc common support to check mask composition. For S, report paired changes within run and descriptive participant intervals. Within a frozen run, the change is in the voxel mean. Across official splits, training and test distributions also vary. Report the comparisons descriptively.

## Measured OPA (H3)

Reuse the archived caption labels, scopes, and five-image-per-arm rule. For each official fold, compare two procedures on measured betas. First restrict the frozen posterior and anterior clusters to S. Then refit the original normalized-weight clustering on S-restricted OPA and orient by centroid y.

Use replication-trained clusters and replication training selection for primary OOD. Use fold-local clusters and training selection for the official-fold endpoints. Preserve missing folds and require all five for a Random or Cluster family average.

Weight-based H3 is unavailable for the full independent OPA because voxels outside M lack trained weights. For an anatomical comparison, split the independent OPA at its median native y in each hemisphere. Apply the same spatial labels within M and across all available independent OPA voxels. Use the same image contrasts and normalization. Report train-defined coverage, missingness, and this anatomical contrast separately.

## Table 1 ranks

Use the saved PNGs, labels, and seeds. On the replication-training S restriction in each matched fLoc target, recompute guide ranks and measured natural ranks with the original fractions and tie rules. Recompute the three frozen contrasts descriptively. For the full independent fLoc comparison, rerank only natural images and keep the original guide ranks. Use the archived 5,353-image natural pool and cached CoCa labels.

For full-fLoc natural ranking and OPA measurement, retain coordinates with finite, nondegenerate training statistics in every session. Report counts. Mark the full-mask endpoint unavailable if any included coordinate lacks an averaged response for evaluation.

Report all estimates, with descriptive t intervals for complete five-person comparisons where interpretable. The analyses use fixed measurements and existing readouts.
