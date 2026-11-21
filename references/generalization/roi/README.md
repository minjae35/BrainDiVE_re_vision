# ROI-level encoder generalization

Moving from Random to Cluster reduced both prediction scores in FFA, OFA, and OPA. FFA scores fell farther than OPA scores in 5/5 participants on both metrics. With OOD stimuli, OPA had higher Pearson r² than in Random and larger mean-response errors than FFA or OFA. The ROI comparisons were nonsignificant after Holm correction.

## Checkpoints and masks

We checked the 60 epoch-100 checkpoints for Sub-01, Sub-03, Sub-05, Sub-06, and Sub-07 against official split IDs, cache counts, output columns, and saved voxel scores. Train and test IDs were disjoint within each split. We normalized by session using training trials and averaged repetitions by image. [Full split design](../README.md) · [Fold data](folds.csv)

| Split | Test images |
|---|---:|
| Random | 1,166–1,167 |
| Tau | 1,167 |
| Cluster | 602–1,535 |
| OOD | 371 |

OOD training uses the full 5,833 standard images. The voxel axis uses finite, nonzero rsquare support in laiongeneral outside EVC.

- FFA combines FFA1 and FFA2. Both FFA and OFA use faceVsOthers z > 2.
- OPA uses the place contrast at z > 2.
- Broad categories use the relevant parcel union with independent localizer z > 2. Supplementary parcels use the encoder axis without the additional z cutoff.

We verified the existing generation columns, OPA membership, native RAS coordinates, and manifest SHA-256. [Frozen definitions](../../replication-protocol.md) · [Voxel counts](sizes.csv)

We averaged Pearson r² and fixed-prediction OLS R² (1 − SSE/SST) across voxels in each ROI, then weighted the five Random or Cluster folds equally within each person and the participants equally. Test-only OOD inference reproduced both stored voxel vectors and the overall error decomposition (absolute and relative tolerances of 0.00002 each). [Participant scores](participants.csv) · [All category and parcel means](group.csv)

## Prediction accuracy by ROI

Each score is mean Pearson r² / OLS R² over 5 participants.

| ROI | Voxel count range | Random | Tau | Cluster | OOD |
|---|---:|---:|---:|---:|---:|
| FFA | 275–349 | 0.2905 / 0.2865 | 0.2971 / 0.2926 | 0.1831 / 0.1335 | 0.2186 / 0.1969 |
| OFA | 129–411 | 0.2591 / 0.2543 | 0.2572 / 0.2524 | 0.1829 / 0.1431 | 0.2008 / 0.1798 |
| OPA | 475–929 | 0.1913 / 0.1873 | 0.1895 / 0.1841 | 0.1298 / 0.1057 | 0.2364 / 0.2015 |

### Cluster minus Random

| ROI | Change in Pearson r² [95% CI] | Change in OLS R² [95% CI] |
|---|---:|---:|
| FFA | −0.1074 [−0.1256, −0.0892] | −0.1529 [−0.1794, −0.1265] |
| OFA | −0.0762 [−0.1016, −0.0508] | −0.1112 [−0.1532, −0.0692] |
| OPA | −0.0615 [−0.0704, −0.0526] | −0.0815 [−0.0943, −0.0687] |

FFA had the largest proportional decline from Random. The FFA-minus-OPA difference in the Cluster change was −0.0459 [−0.0632, −0.0286] for Pearson r² and −0.0714 [−0.0943, −0.0485] for OLS R². Both differences had the same direction in 5/5 participants (exact p = 0.0625, Holm p = 0.375). On OOD images, OPA led the group mean for both scores and ranked first in 3/5 participants for each. [All paired contrasts](contrasts.csv)

![Both predictive scores in the three primary ROIs, individual Cluster declines, and OOD mean response errors](roi_generalization.png)

Upper panels show split means. Below, points are participant Cluster−Random differences (left) and squared standardized OOD mean errors (right). [Vector PDF](roi_generalization.pdf)

## OOD mean error

For each voxel, r² − OLS R² = b² + (q − r)², where b is mean error in measured SD units, q is the predicted-to-measured SD ratio, and r is signed correlation. Across all 371 images from 9 OOD types, OPA b² exceeded FFA by +0.0097 [0.0040, 0.0153] and OFA by +0.0099 [0.0043, 0.0155] (5/5 for each, Holm p = 0.1875). FFA minus OFA was +0.0003 [−0.0018, 0.0024]. Among broad categories, text had the largest mean underprediction and b². [Error components by participant](ood_calibration.csv)

## OPA cluster contrast

Images used to define the replication OPA clusters appeared in the test sets for Random (930–955 per fold), Tau (940–951), and Cluster (465–1,284). We used the full localizer-defined OPA for those split comparisons. The 371 OOD images had 0 overlap, so we could evaluate the frozen cluster contrast there.

Across OOD images, predicted and measured posterior-minus-anterior responses had mean r = 0.5800 [0.539, 0.621] and OLS R² = 0.3234 [0.276, 0.371]. The earlier 641 shared natural images gave participant r = 0.622–0.766 under different stimuli, encoders, and normalization. This analysis scores prediction of a measured response difference. The fold-local H3 analysis tests selectivity. [Individual OPA contrasts](opa_contrast.csv) · [Fold-local measured H3](../../opa_methods/README.md)

![Scores by split for category masks and individual parcels](all_rois.png)

The matrices include the primary ROIs, category unions, supplementary parcels, and OPA subregions. Dashes mark comparisons excluded due to overlap with cluster-definition images. [Vector PDF](all_rois.pdf)

## Inference and replay

Tests enumerate 32 paired sign assignments across five participants, with a minimum two-sided p of 0.0625. Pointwise 95% CIs are unadjusted t intervals.

| Holm family | Contrasts |
|---|---:|
| Primary split minus Random | 18 |
| Supplementary split minus Random | 78 |
| Primary ROI ranks | 24 |
| Between-ROI differences in Cluster decline | 6 |
| Squared OOD mean error | 3 |

ROI overlap, voxel counts, test stimuli, and unadjusted measurement reliability limit interpretation of absolute ranks. MPA contributed 0 encoder voxels in all 5 participants. The category analyses exclude food.

Run from the project root in braindive with a new output path under an existing directory.

```bash
/venv/braindive/bin/python -m laion_pipeline.roi_generalization references/generalization/roi_check
```

[Full tables and diagnostics](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generalization/roi/README.md)
