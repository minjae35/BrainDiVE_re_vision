# Precision mapping and the BrainDiVE ROI definitions

The 2026-11-19 audit recovered the existing FFA, OFA, and OPA columns for all five participants and verified all 60 official splits. The audit focused on when the localizer map was thresholded relative to resampling. In the main analysis, we thresholded the map after resampling it to the beta grid. We evaluated the alternative order separately for H3 because it changes voxel membership.

## Release and coverage

Precision mapping was released November 4, merged into the package November 5, and announced November 18. The installed loader and upstream matched `0.2.0 @ cf5f97404f654410db75964210cefe5fa04f9d77` across 104 Python and split files. The November 17 installation predates the Sub-01 training artifacts. Individual run configs lack the loader commit. [Release history](https://laion-fmri.hebartlab.com/release-history.html) · [Environment](../readiness/requirements-analysis.txt)

The update adds map and localizer API access and distinguishes 5 main participants from 7 mapping participants. Sub-04 and Sub-08 lack the main image-viewing sessions, trial betas, 1.8 mm derivatives, and the object localizer. Encoder and H3 analyses therefore still use five participants.

### Food target

The five fLoc targets are faces, bodies, places, objects, and characters. The run-level maps and public ROI listings contain no independent food contrast. The objects-versus-scrambled contrast and stimulus food labels are different measurements from neural food selectivity. The food-dependent Fig. 7, Table 3, and Mean5 comparisons are unavailable. [fLoc design](https://laion-fmri.hebartlab.com/localizers.html)

## Alignment and threshold order

We checked headers, indices, and masks. Local MD5s matched S3 ETags for 40 compressed masks and maps. The master metadata and stimulus HDF5 contained 25,052 entries. Trial-to-beta and image mappings matched across 5 participants × 30 sessions (31,856 trials per participant). Native coordinates agreed within 0.000052 mm at grid corners. This check covered file and coordinate alignment; it did not rehash the full beta files or rerun checkpoint inference.

All 60 split caches matched the epoch-100 output widths, with disjoint names within each split. Visually similar images and shared pretraining exposure are still possible. The original columns intersect the fLoc parcels and contrast mask with finite nonzero rsquare in laiongeneral, excluding EVC. FFA combines FFA1 ∪ FFA2, and broad category masks use parcel unions.

### Threshold the resampled map

The 1.8 mm z maps use trilinear interpolation of the 1.5 mm GLM maps. Applying the cutoff of 2 to the interpolated values is descriptive. In the exploratory comparison we applied > 2 on the source grid first and sampled the binary mask by nearest neighbor. Every ROI changed, with Dice of .8520–.9195 for FFA and .8851–.9469 for OFA. The later H3 sensitivity analysis used these masks. [Voxel overlaps](mask_overlap.csv) · [Validation code](check_inputs.py) · [H3 threshold-order analysis](../opa_threshold/protocol.md)

> We intersected participant-specific localizer parcels with a cutoff of 2 on the localizer contrast maps resampled to the 1.778-mm beta grid and restricted them to the encoder voxel set. The cutoff on these interpolated values is descriptive. The localizer was acquired separately, whereas the common voxel support included a main-experiment visual-responsiveness mask.

## Image labels and H3

As of November 19, we found no new public Image Labels files, codebook, or rater records. The available master metadata, captions, and shared-image segmentations leave enclosure, naturalness, distance, and layout without independent labels. A later release would need checks for IDs, coverage, annotator provenance, agreement, crossed cell counts, and common support before linking labels to fMRI. Annotation on these same stimuli would check measurement validity.

Primary OOD H3 used 11 indoor and 12 outdoor-nature images out of 371. The estimate was +0.275 [0.189, 0.361], positive in 5/5 participants (exact p = .0625, Holm p = .1875). The explicit cue screen found 0 images with both enclosure and natural/built labels. Method 2 had 14 positive, 6 negative, and 5 unavailable folds out of 25, leaving the complete-grid mean unavailable. The maps document the existing mask definitions and five-participant analyses. [Measured H3](../opa_robustness/README.md) · [Fold support](../opa_methods/README.md)

## Replay

Run from the repository root. The command writes CSV to standard output.

```sh
PYTHONPATH=. /venv/braindive/bin/python -B references/precision_mapping_audit/check_inputs.py
```

[Existing checkpoint and evaluation vector checks](../../laion_pipeline/roi_generalization.py) · [Comparison of outcome measures](../submission_audit/README.md) · [Existing generation ROI definitions](../../laion_pipeline/replication.py) · [Existing H3 cluster definitions](../../laion_pipeline/opa_methods.py)

[Data bucket changelog](https://laion-fmri.s3.us-west-2.amazonaws.com/CHANGES) · [Upstream code comparison](https://github.com/ViCCo-Group/LAION-fMRI/compare/cf82765ced029de81c3bec7254b8cbd6a65e3686...cf5f97404f654410db75964210cefe5fa04f9d77) · [Official participant and space tables](https://laion-fmri.hebartlab.com/dataset_at_a_glance.html) · [Experimental design](https://laion-fmri.hebartlab.com/experimental_design.html) · [Public localizer inventory](https://laion-fmri.s3.us-west-2.amazonaws.com/?list-type=2&prefix=derivatives/localizers/&delimiter=/) · [Original paper](https://arxiv.org/pdf/2306.03089) · [Participant inventory for public beta data](https://laion-fmri.s3.us-west-2.amazonaws.com/?list-type=2&prefix=derivatives/glmsingle-tedana/&delimiter=/) · [Official ROI definitions](https://laion-fmri.hebartlab.com/rois.html) · [Official z-map sidecar](https://laion-fmri.s3.us-west-2.amazonaws.com/derivatives/localizers/sub-03/ses-4BarScreenfLoc/func/sub-03_ses-4BarScreenfLoc_task-floc_space-T1w_res-1pt8_contrast-placeVsOthers_stat-z_statmap.json) · [Official stimulus derivatives](https://laion-fmri.hebartlab.com/stimulus_derivatives.html) · [Public file listing](https://laion-fmri.s3.us-west-2.amazonaws.com/?list-type=2&prefix=stimuli/&delimiter=/)

[Full comparisons, checks, and methodological details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/precision_mapping_audit/README.md)
