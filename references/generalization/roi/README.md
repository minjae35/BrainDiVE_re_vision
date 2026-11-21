# Prediction of fMRI responses in FFA, OFA, and OPA across data splits

Across the 60 official splits, we compared predicted and measured fMRI betas on test images. Both scores fell from Random to Cluster in FFA, OFA, and OPA. FFA declined more than OPA in 5/5 participants for both metrics. Under OOD, OPA had higher Pearson r² than under Random and greater mean response error than either face ROI. These are within-participant patterns. No ROI difference was significant after Holm correction of the two-sided exact tests with 5 participants.

## Evaluation units and verification

We verified the output dimensions, the two stored voxel-wise score vectors, and the previously reported split means for the 60 fixed epoch-100 checkpoints from Sub-01, Sub-03, Sub-05, Sub-06, and Sub-07. Official image IDs and counts matched the caches, and the training and test sets were disjoint within each split. The existing pipeline normalizes betas by session using training trials and averages repetitions of each image. The Random test sets contain 1,166–1,167 images per fold, Tau contains 1,167 images, and Cluster contains 602–1,535 images per fold. OOD uses 5,833 standard stimuli for training and a separate set of 371 shared images for evaluation in all five participants. [Overall analysis and split design](../README.md) · [Split-level checks and ROI scores](folds.csv)

For each participant, we retained the original order of voxel columns in the rsquare brain mask and selected those inside laiongeneral and outside EVC to align them with the encoder outputs. We applied faceVsOthers z>2 to FFA (FFA1 ∪ FFA2) and to the OFA parcel, and the place contrast z>2 to the OPA parcel. The face, scene, body, and text category masks intersect the union of the relevant parcels with the corresponding independent localizer map thresholded at z>2. We verified the column indices against those used for generation. For OPA, we also verified the union of the two fixed clusters, the native RAS coordinates of each column, and the manifest SHA-256. The supplementary parcel analyses below use the same encoder axis without an additional z threshold. [Frozen replication definitions](../../replication-protocol.md) · [Voxel counts by participant](sizes.csv)

We averaged two voxel-wise scores within each ROI: Pearson r² across test images and fixed-prediction OLS R² (1−SSE/SST). Test data were evaluated without refitting. For Random and Cluster, we weighted the five folds equally within each participant before weighting the five participants equally. Larger ROIs, folds, and participant voxel counts therefore carry no extra weight in the group mean. We recomputed only the test predictions needed for OOD error decomposition. Both voxel-wise vectors matched the stored results for every participant (absolute and relative tolerances of 0.00002 each), as did the overall higher-visual means and the OOD decomposition. [Participant-level scores](participants.csv) · [Group means](group.csv)

## Predictive performance by split

**Table 1.** Each cell gives the mean Pearson r² / OLS R² across 5 participants. The primary analysis and the supplementary parcel analysis without an additional z threshold can include different voxels for the same named ROI.

| ROI | Voxel count range | Random | Tau | Cluster | OOD |
|---|---:|---:|---:|---:|---:|
| FFA | 275–349 | 0.2905 / 0.2865 | 0.2971 / 0.2926 | 0.1831 / 0.1335 | 0.2186 / 0.1969 |
| OFA | 129–411 | 0.2591 / 0.2543 | 0.2572 / 0.2524 | 0.1829 / 0.1431 | 0.2008 / 0.1798 |
| OPA | 475–929 | 0.1913 / 0.1873 | 0.1895 / 0.1841 | 0.1298 / 0.1057 | 0.2364 / 0.2015 |
| Face | 422–791 | 0.2798 / 0.2755 | 0.2830 / 0.2785 | 0.1821 / 0.1348 | 0.2115 / 0.1898 |
| Scene | 872–1,626 | 0.2180 / 0.2138 | 0.2133 / 0.2085 | 0.1446 / 0.1161 | 0.2667 / 0.2288 |
| Body | 1,120–1,756 | 0.2886 / 0.2835 | 0.2886 / 0.2824 | 0.1898 / 0.1465 | 0.2269 / 0.1876 |
| Text | 183–499 | 0.1709 / 0.1658 | 0.1680 / 0.1625 | 0.1090 / 0.0859 | 0.1058 / 0.0379 |
| All higher-visual voxels | 7,807–9,248 | 0.1762 / 0.1704 | 0.1739 / 0.1674 | 0.1165 / 0.0893 | 0.1740 / 0.1317 |

Scores for all four splits are also provided for the FFA1, FFA2, OFA, OPA, PPA, EBA, FBA, VWFA1, and VWFA2 parcels. For example, the two scores under OOD were 0.2715 / 0.2348 in PPA and 0.0869 / 0.0089 in VWFA2. VWFA2 estimates warrant particular caution because the ROI contained 10–149 voxels per participant. For all 5 participants, MPA contributed 0 voxels to the encoder. Food lacked a validated independent localizer. [Comparison across all ROIs](group.csv)

![Both predictive scores in the three primary ROIs, individual Cluster declines, and OOD mean response errors](roi_generalization.png)

**Figure 1.** The upper panels show means across 5 participants by split. The lower left panel shows within-participant Cluster−Random differences. The lower right panel shows squared standardized voxel-wise mean errors under OOD. In the lower panels, circles represent individual participants and diamonds represent the mean across 5 participants. [Vector PDF](roi_generalization.pdf)

![Scores by split for category masks and individual parcels](all_rois.png)

**Figure 2.** Participant means for the three primary ROIs, category unions, parcels without an additional z threshold, and OPA subregions. Both panels use the same color scale. Dashes indicate conditions excluded because the images used to define the clusters overlapped with the test images. [Vector PDF](all_rois.pdf)

## Declines under Cluster and ROI rankings

**Table 2.** Mean paired differences for Cluster−Random and pointwise 95% t confidence intervals (df=4). Differences were negative in all five participants for both metrics in all three ROIs.

| ROI | Change in Pearson r² [95% CI] | Change in OLS R² [95% CI] |
|---|---:|---:|
| FFA | −0.1074 [−0.1256, −0.0892] | −0.1529 [−0.1794, −0.1265] |
| OFA | −0.0762 [−0.1016, −0.0508] | −0.1112 [−0.1532, −0.0692] |
| OPA | −0.0615 [−0.0704, −0.0526] | −0.0815 [−0.0943, −0.0687] |

Subtracting the OPA change from the FFA change within each participant yielded mean differences of −0.0459 [−0.0632, −0.0286] for Pearson r² and −0.0714 [−0.0943, −0.0485] for OLS R². Each contrast had the same direction in 5/5 participants, with exact p=0.0625 and Holm p=0.375 for both metrics. The ROIs also differed at baseline, with higher Random scores in FFA than in OPA. FFA also showed the largest mean proportional decline relative to each participant's Random score. For Pearson r², the declines were 36.9% for FFA, 29.6% for OFA, and 32.1% for OPA. For OLS R², the corresponding declines were 53.3%, 43.7%, and 43.5%. The earlier whole-voxel analysis found lower nearest-training-image feature similarity and lower test response variance for Cluster. The present contrast does not determine whether the absence of particular facial features caused the decline in FFA.

The order of the three ROIs matched each participant's Random ranking in 5/5 for Tau, 4/5 for Cluster, and 1/5 for OOD using Pearson r². For OLS R² the counts were 5/5, 3/5, and 2/5. Under Cluster, the mean Pearson r² differed by 0.0002 between FFA and OFA, and OFA had higher OLS R². OPA had the highest group mean on both OOD metrics but ranked 1st in only 3/5 participants for each. Rankings varied across splits. [Individual scores](participants.csv) · [All paired ROI contrasts](contrasts.csv)

## OOD mean response error

For each voxel, let b=(mean prediction−mean measurement)/measured standard deviation, q=predicted standard deviation/measured standard deviation, and r=signed Pearson correlation. Then r²−OLS R²=b²+(q−r)². Table 3 averages each term across voxels and then across participants. Mean b indicates the direction of overprediction or underprediction. Mean b² quantifies the magnitude of the squared error before positive and negative errors can cancel. [Participant-level decomposition](ood_calibration.csv)

| ROI | Mean b | Mean b² | Mean (q−r)² |
|---|---:|---:|---:|
| FFA | −0.0381 | 0.0154 | 0.0062 |
| OFA | −0.0111 | 0.0151 | 0.0058 |
| OPA | +0.0065 | 0.0251 | 0.0098 |
| Face | −0.0250 | 0.0155 | 0.0062 |
| Scene | +0.0492 | 0.0266 | 0.0114 |
| Body | −0.1131 | 0.0334 | 0.0059 |
| Text | −0.1968 | 0.0610 | 0.0070 |

Positive and negative errors canceled in the OPA mean, but b² was higher in OPA than in FFA by +0.0097 [0.0040, 0.0153] and higher than in OFA by +0.0099 [0.0043, 0.0155] (5/5 participants for each, Holm p=0.1875). The FFA−OFA difference was +0.0003 [−0.0018, 0.0024]. Text had the greatest mean underprediction and largest b² of the four categories. Mean signed error was negative in 5/5 participants for both text and body. These results pool all 371 OOD images across 9 stimulus types. The analysis did not test whether the same pattern held within each type.

## OPA subregions and their relationship to the replication

The fixed OPA weight clusters from the replication depend on the training images. These images overlapped with the generalization test sets by 930–955 images per Random fold, 940–951 for Tau, and 465–1,284 for Cluster. For these three split schemes, the primary analysis used only the full OPA defined by the independent localizer. The 371 OOD test images had 0 overlap, which permitted evaluation of the fixed posterior and anterior clusters.

**Table 4.** For each OOD image, we computed the posterior mean minus the anterior mean separately for predicted and measured betas, then compared the two contrasts across images. Here r is the signed correlation.

| Participant | Pearson r | OLS R² |
|---|---:|---:|
| Sub-01 | 0.5483 | 0.2803 |
| Sub-03 | 0.5959 | 0.3527 |
| Sub-05 | 0.6190 | 0.3606 |
| Sub-06 | 0.5424 | 0.2855 |
| Sub-07 | 0.5946 | 0.3381 |
| Mean | 0.5800 | 0.3234 |

The descriptive 95% t intervals for the unweighted group means were r [0.539, 0.621] and OLS R² [0.276, 0.371]. On the earlier set of 641 shared natural images, correlations for the contrast defined in the same direction were r=0.622–0.766. The stimuli, encoders, and normalization differ, so comparing these correlation ranges does not identify a causal effect of OOD stimuli. Separately from the image-wise cluster contrast in Table 4, **ROI averages of individual voxel scores** under OOD were 0.2201 / 0.1874 for posterior OPA and 0.2463 / 0.2089 for anterior OPA. [Posterior−anterior contrast](opa_contrast.csv) · [Earlier results](../README.md)

| Assessment | Evidence and scope |
|---|---|
| Reproduced or verified on independent stimuli | The overall split results matched the previous analysis, and the direction of the decline under Cluster recurred in 5/5 participants across all three primary ROIs and both metrics. Predictions of image-wise differences in measured responses between the two fixed OPA clusters, which correspond to Fig. 6 of the original paper, were positively correlated with measured differences on OOD stimuli. |
| Partially replicated | In the earlier Fig. 4 / Table 1 pilot and follow-up, the generation advantage for face and scene was in the expected direction, and body and text showed no advantage even with 100 seeds. In the Fig. 5 / Table 2 comparison, predicted target responses increased in 20/20 independent encoder pairs, while relative selectivity was positive in 20/20 for OFA and 11/20 for FFA. The OPA semantic attributes in Fig. 8 / Table 4 agreed in direction only for some attributes. The present natural-image and OOD scores quantify different outcomes from the generation experiments. |
| Unverified | Measured category selectivity across splits (e.g., the difference in measured response to faces and nonfaces), common anatomical boundaries and semantic preferences for OPA subregions, persistence of diffusion guidance effects when training on other splits, and measured neural responses to generated images. Food ROI and human ratings were not evaluated. |

## Statistical interpretation and reproduction

The 5 participants were the independent units. Effect sizes are mean paired differences in the original metric units. The two-sided exact sign-flip test assumed sign exchangeability of participant differences and enumerated 32 sign assignments. Holm correction was applied separately to 18 primary ROI split−Random contrasts, 78 supplementary ROI split−Random contrasts, 24 contrasts for primary ROI rankings, 6 between-ROI differences in the Cluster decline, and 3 contrasts in squared OOD mean error. The minimum two-sided exact p-value is 0.0625. The pointwise 95% CIs are unadjusted t intervals that assume approximate normality. An interval excluding 0 therefore needs to be interpreted separately from the adjusted test result. [Effects, confidence intervals, directional agreement, and exact and Holm-adjusted p-values](contrasts.csv)

ROIs overlap and vary in size across participants. Scores were unadjusted for measurement reliability or noise ceilings. Test image range, repetition counts, and response variance influence predictive scores and limit their interpretation as rankings of biological selectivity. Inference is conditional on these participants' images and official splits. Independent repeats of the same test images could help assess whether ROI-level reliability contributes to the Cluster decline or the OOD error for text.

To recompute the results, run the command below from the project root in the braindive environment. The final argument is a new path under an existing parent directory. The command writes CSV files and figures and uses the original models and scores as inputs.

```bash
/venv/braindive/bin/python -m laion_pipeline.roi_generalization references/generalization/roi_check
```
