# ROI-level encoder generalization

Across the 60 official splits, both prediction metrics declined from Random to Cluster in FFA, OFA, and OPA. FFA declined more than OPA in 5/5 participants for each metric. Under OOD, OPA had higher Pearson r² than under Random, alongside greater mean-response error than either face ROI. No ROI difference was significant after Holm correction.

## Evaluation

We verified the 60 epoch-100 checkpoints for Sub-01, Sub-03, Sub-05, Sub-06, and Sub-07 against official split IDs, cache counts, output columns, and saved voxel scores. Train and test IDs were disjoint within each split. Training trials determine session normalization and repetitions are averaged by image. Test sizes are 1,166–1,167 per Random fold, 1,167 for Tau, 602–1,535 per Cluster fold, and 371 for OOD. OOD trains on 5,833 standard images. [Full split design](../README.md) · [Fold data](folds.csv)

The encoder axis is finite, nonzero rsquare support, restricted to laiongeneral outside EVC. FFA combines FFA1 and FFA2. FFA and OFA use faceVsOthers z>2, OPA uses the place contrast z>2, and broad categories use the relevant parcel union with independent localizer z>2. Supplementary parcel scores use the encoder axis without the additional z cutoff. We checked existing generation columns, OPA membership, native RAS coordinates, and the manifest SHA-256. [Frozen definitions](../../replication-protocol.md) · [Voxel counts](sizes.csv)

Scores average Pearson r² and fixed-prediction OLS R² (1−SSE/SST) within each ROI. The five Random or Cluster folds are weighted equally within person, then participants are weighted equally. Test-only OOD inference reproduced both stored vectors and the overall error decomposition (absolute and relative tolerances of 0.00002 each). [Participant scores](participants.csv) · [All category and parcel means](group.csv)

## Split effects

Each cell gives mean Pearson r² / OLS R² over 5 participants.

| ROI | Voxel count range | Random | Tau | Cluster | OOD |
|---|---:|---:|---:|---:|---:|
| FFA | 275–349 | 0.2905 / 0.2865 | 0.2971 / 0.2926 | 0.1831 / 0.1335 | 0.2186 / 0.1969 |
| OFA | 129–411 | 0.2591 / 0.2543 | 0.2572 / 0.2524 | 0.1829 / 0.1431 | 0.2008 / 0.1798 |
| OPA | 475–929 | 0.1913 / 0.1873 | 0.1895 / 0.1841 | 0.1298 / 0.1057 | 0.2364 / 0.2015 |

| ROI | Change in Pearson r² [95% CI] | Change in OLS R² [95% CI] |
|---|---:|---:|
| FFA | −0.1074 [−0.1256, −0.0892] | −0.1529 [−0.1794, −0.1265] |
| OFA | −0.0762 [−0.1016, −0.0508] | −0.1112 [−0.1532, −0.0692] |
| OPA | −0.0615 [−0.0704, −0.0526] | −0.0815 [−0.0943, −0.0687] |

The FFA-minus-OPA difference in the Cluster decline was −0.0459 [−0.0632, −0.0286] for Pearson r² and −0.0714 [−0.0943, −0.0485] for OLS R², with the same direction in 5/5 participants for both (exact p=0.0625, Holm p=0.375). FFA also had the largest proportional decline from Random. OPA ranked first on both OOD group means and in only 3/5 participants for each metric. [All paired contrasts](contrasts.csv)

![Both predictive scores in the three primary ROIs, individual Cluster declines, and OOD mean response errors](roi_generalization.png)

Upper panels show split means. Below, points are participant Cluster−Random differences (left) and squared standardized OOD mean errors (right). [Vector PDF](roi_generalization.pdf)

## OOD error and OPA

For each voxel, the error decomposition is r²−OLS R²=b²+(q−r)², with mean error b in measured SD units, SD ratio q, and signed correlation r. OPA b² exceeded FFA by +0.0097 [0.0040, 0.0153] and OFA by +0.0099 [0.0043, 0.0155] (5/5 for each, Holm p=0.1875). The FFA−OFA difference was +0.0003 [−0.0018, 0.0024]. Text had the largest mean underprediction and b² among broad categories. These estimates pool all 371 images across 9 OOD types. [Error components by participant](ood_calibration.csv)

The replication OPA clusters' training images overlapped with test images for Random (930–955 per fold), Tau (940–951), and Cluster (465–1,284). Those comparisons use the full localizer-defined OPA. The 371 OOD images had 0 overlap. Across images, predicted and measured posterior−anterior differences had mean r=0.5800 [0.539, 0.621] and OLS R²=0.3234 [0.276, 0.371]. The earlier 641 shared natural images yielded participant r=0.622–0.766 with different stimuli, encoders, and normalization. The contrast does not measure semantic selectivity itself. [Individual OPA contrasts](opa_contrast.csv) · [Fold-local measured H3](../../opa_methods/README.md)

![Scores by split for category masks and individual parcels](all_rois.png)

The matrices include the primary ROIs, category unions, supplementary parcels, and OPA subregions. Dashes mark comparisons excluded due to overlap with cluster-definition images. [Vector PDF](all_rois.pdf)

## Inference and replay

Tests enumerate 32 paired sign assignments over five participants. Holm family sizes were 18 for primary and 78 for supplementary split−Random contrasts, 24 for primary ROI ranks, 6 for between-ROI differences in Cluster decline, and 3 for squared OOD mean error. The minimum two-sided p is 0.0625. Pointwise 95% CIs are unadjusted t intervals. ROI overlap, differences in voxel count and test stimuli, and unadjusted measurement reliability limit interpretation of absolute ROI rankings. MPA contributed 0 encoder voxels in all 5 participants. Food was not evaluated.

Run from the project root in braindive with a new output path under an existing directory.

```bash
/venv/braindive/bin/python -m laion_pipeline.roi_generalization references/generalization/roi_check
```

[Full tables and diagnostics](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generalization/roi/README.md)
