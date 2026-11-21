# Cross-split generalization of BrainDiVE encoders on LAION-fMRI

Holding out a CLIP feature cluster reduced encoder accuracy in all five participants. Across the 371 OOD images, mean Pearson r² was close to Random, while fixed-prediction OLS R² was lower in every participant. Both metrics evaluate predictions of measured fMRI responses in higher-visual voxels.

## Design and primary results

We used participant-specific linear readouts on frozen OpenCLIP ViT-B/16 features and evaluated the prespecified epoch 100 checkpoint. Session betas were normalized using training trials only. Repeats stayed in one partition and were averaged per image. From the 5,833 standard stimuli per participant, Random used 5-fold cross-validation and Cluster held out each of 5 k-means clusters in CLIP feature space. Tau used one split that reduced close training neighbors while limiting overall distribution shift. OOD trained on all 5,833 standard stimuli and tested on 371 separate images shared by all five participants. [Official split documentation](https://laion-fmri.hebartlab.com/train_test_splits.html)

**Table 1. Mean voxel scores by participant.** Each cell gives Pearson r² / OLS R². Pearson r² is the squared voxel-wise correlation across test images. OLS R² is 1 − SSE/SST for the same fixed predictions. We did not refit a slope or intercept on the test data. Voxels were weighted equally first, followed by equal weighting of the five folds for Random and Cluster. The final row is the equally weighted participant mean. [Participant-level scores](participants.csv) · [Scores for all 60 splits](folds.csv)

| Participant | Random | Tau | Cluster | OOD |
|---|---:|---:|---:|---:|
| Sub-01 | 0.1469 / 0.1398 | 0.1479 / 0.1390 | 0.0985 / 0.0747 | 0.1461 / 0.0810 |
| Sub-03 | 0.2056 / 0.2006 | 0.2030 / 0.1981 | 0.1354 / 0.1035 | 0.2126 / 0.1767 |
| Sub-05 | 0.1699 / 0.1637 | 0.1649 / 0.1579 | 0.1141 / 0.0862 | 0.1773 / 0.1381 |
| Sub-06 | 0.1807 / 0.1756 | 0.1775 / 0.1725 | 0.1182 / 0.0930 | 0.1633 / 0.1283 |
| Sub-07 | 0.1781 / 0.1722 | 0.1761 / 0.1692 | 0.1164 / 0.0891 | 0.1708 / 0.1346 |
| **Mean** | **0.1762 / 0.1704** | **0.1739 / 0.1674** | **0.1165 / 0.0893** | **0.1740 / 0.1317** |

**Table 2. Within-participant split differences (condition − Random).** The 5 participants were the independent units of analysis. The two-sided exact sign-flip test enumerated 32 assignments under sign exchangeability of participant differences. Holm correction covered the six contrasts. The 95% CIs are pointwise t intervals for the mean paired difference across participants (df=4). [Contrast statistics](contrasts.csv)

| Metric | Condition | Mean difference | 95% CI | Participants with scores above Random | Exact p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| Pearson r² | Tau | −0.0024 | [−0.0050, +0.0003] | 1/5 | 0.1250 | 0.375 |
| Pearson r² | Cluster | −0.0597 | [−0.0698, −0.0496] | 0/5 | 0.0625 | 0.375 |
| Pearson r² | OOD | −0.0022 | [−0.0152, +0.0108] | 2/5 | 0.6250 | 0.625 |
| OLS R² | Tau | −0.0030 | [−0.0052, −0.0008] | 0/5 | 0.0625 | 0.375 |
| OLS R² | Cluster | −0.0811 | [−0.0954, −0.0668] | 0/5 | 0.0625 | 0.375 |
| OLS R² | OOD | −0.0386 | [−0.0569, −0.0203] | 0/5 | 0.0625 | 0.375 |

The minimum two-sided exact p-value with 5 participants is 0.0625. None of the six contrasts was significant after correction. Some unadjusted t intervals exclude 0 under approximate normality of participant differences. The small Tau and OOD Pearson r² differences do not establish equivalence. Inference is conditional on the stimuli and official splits. OOD and Random differ in both training size and test composition, so their contrast does not isolate a causal effect of OOD stimuli.

![Split scores and within-participant differences from Random](generalization.png)

**Figure 1.** The upper panels show participant scores and the mean across 5 participants (black diamonds). The lower panels show the mean paired differences and 95% CIs from Table 2. [Vector PDF](generalization.pdf)

## Evidence for and interpretation of the performance drop under Cluster

Both scores in all 25 Cluster folds were below the participant's Random 5-fold mean. Cluster used 4,298–5,231 training stimuli per fold and Random used 4,666–4,667. Scores also fell in the 5 Cluster folds with more training stimuli than the corresponding Random average. Weighting folds by test-set size yielded a Cluster mean of 0.1159 / 0.0884, close to the primary result.
Using released unit-normalized CLIP ViT-H/14 features, we measured each test image's cosine similarity to its nearest training image. Means were 0.6404 for Random, 0.5872 for Tau, and 0.5810 for Cluster. The mean voxel-wise variance of measured test betas across images was 0.3104, 0.3115, and 0.2914, respectively. Cluster had lower nearest-neighbor similarity and response variance than Random in all 5 participants. These are split diagnostics. The encoder uses ViT-B/16. [Split-level diagnostics](folds.csv)
The decline in both scores is consistent with holding out an entire region of feature space and assessing only within-cluster variation at test. Tau reduced nearest-neighbor similarity by nearly the same amount, with little loss of accuracy. Neither nearest-neighbor distance nor training size alone readily explains the Cluster decline. The 60 runs did not independently vary feature-space coverage, test response range, or measurement reliability.

## Why correlation and absolute predictive accuracy diverged under OOD

**Observation.** The mean across 5 participants for Pearson r² − OLS R² was 0.0059 for Random and 0.0423 for OOD. Adding a constant to the predictions or changing their scale leaves Pearson r² unchanged, and squaring removes the sign of the correlation. OLS R² retains these prediction errors. Mean signed voxel-wise Pearson r was +0.3801 across the pooled OOD set.

We used the existing epoch-100 checkpoints for inference on test images only. For each participant, we first verified that the voxel-wise vectors recomputed over all 371 images matched the stored vectors for both metrics (absolute and relative tolerances of 0.00002 each). For each voxel, let q be the ratio of predicted to measured standard deviations, r the signed correlation, and b the mean prediction error divided by the measured standard deviation. Then **r² − R² = b² + (q − r)²**. Applying this identity to the data, **0.0322 (76.2%)** of the OOD gap of 0.0423 was attributable to mean-level error and **0.0101** to a mismatch between scale and correlation. The denominator for 76.2% is the within-OOD difference between the two metrics. The decomposition does not identify which stimulus features or physiological factors produced the mean-level error. [Decomposition by participant and stimulus type](ood_types.csv)

**Table 3. Descriptive statistics for the official OOD stimulus types.** Voxel-wise scores were recomputed within each type and participants were weighted equally. The pooled result for 371 images also reflects between-type response variation, so the final row cannot be reconstructed as a weighted mean of the preceding rows.

| Type | Images | Pearson r² | OLS R² | Signed Pearson r |
|---|---:|---:|---:|---:|
| cropped | 60 | 0.1210 | 0.0297 | 0.2934 |
| gabor | 10 | 0.1754 | −0.5770 | 0.0918 |
| gaudy | 24 | 0.1248 | −0.0209 | 0.2733 |
| illusion-classic | 21 | 0.1061 | −0.2339 | 0.2142 |
| illusion-natural | 8 | 0.2504 | −0.2218 | 0.3432 |
| relations | 72 | 0.1386 | 0.0882 | 0.3217 |
| selfmade | 30 | 0.1603 | 0.0192 | 0.3391 |
| shape | 82 | 0.0787 | −0.1418 | 0.2106 |
| unusual | 64 | 0.1600 | 0.0802 | 0.3360 |
| **Overall** | **371** | **0.1740** | **0.1317** | **0.3801** |

All 5 participants had negative mean OLS R² for Gabor, both illusion types, and shape, indicating large residuals relative to the baseline given by each type's mean measured test response. Sample squared correlations can be large by chance for types with 8–10 images, and response variance also differs across types. The type-specific results are therefore exploratory and descriptive.

![Participant distributions of both scores by OOD stimulus type](ood_types.png)

**Figure 2.** Parentheses give the number of images of each type. Points represent individual participants and diamonds represent the mean across 5 participants. The two metrics use different horizontal axis ranges. [Vector PDF](ood_types.pdf)

## Relationship to the replication experiments

The replication encoders were trained on 4,712 unique natural images per participant and achieved mean Pearson r² values of 0.2159–0.2829 on 641 shared LAION images (mean across 5 participants 0.2571). The Random mean in this analysis was 0.1762. Test image composition, repetition counts, and the training trials used for normalization differed, so subtracting these scores does not estimate a split effect. Interpretation of generalization used the within-participant comparisons across official splits in Table 2. [Replication design](../replication-protocol.md) · [Original BrainDiVE paper](https://arxiv.org/pdf/2306.03089)

In the earlier generation pilot and follow-up, face and scene showed category selectivity in the expected direction. The 100-seed body and text evaluations did not reproduce a generation advantage over the highest-ranked natural images by measured response. In the independent FFA–OFA evaluation, predicted target responses increased for both regions in 20/20 generator–evaluator pairs, and relative selectivity was positive in 20/20 for OFA and 11/20 for FFA. On the shared natural stimuli, correlations between predicted and measured OPA cluster differences ranged from r=0.622–0.766. Responses to generated images were encoder predictions. The later paper-scale Table 1 comparison is reported separately. [Paper-scale results](../generation_audit/paper_scale/results.md)

These 60 runs evaluated **encoder prediction of measured fMRI responses to official test stimuli**. A higher-visual voxel average cannot directly establish the selectivity of individual ROIs or the effect of diffusion generation. Open questions include whether ROI-specific predictive accuracy and inter-ROI contrasts persist across Cluster and OOD, and whether guidance from encoders trained on other splits produces similar semantic differences. Claims about neural responses to generated stimuli require independent measurements on those stimuli.

**Reproduction.** The analysis reads stored inputs and writes tables and figures to a new directory. From the project root, run `python -m laion_pipeline.generalization_analysis <new_output_directory>` with the braindive Python interpreter. Only the OOD analysis uses CUDA inference. The workflow fits no models and performs no diffusion sampling.
