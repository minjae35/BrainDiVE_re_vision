# Encoder generalization across LAION-fMRI splits

Holding out a CLIP feature cluster reduced both measures of fMRI prediction accuracy in all five participants. On the 371 pooled OOD images, Pearson r² was close to Random (0.1740 vs 0.1762) and fixed-prediction OLS R² was lower (0.1317 vs 0.1704).

## Readouts and data splits

We evaluated the prespecified epoch-100 linear readouts on frozen OpenCLIP ViT-B/16 features against measured higher-visual fMRI responses. For each split, we normalized session betas using training trials, kept repeats of an image in the same partition, and averaged them per image.

| Split | Test set |
|---|---|
| Random | One of 5 random folds over 5,833 standard stimuli |
| Tau | Images selected to have fewer close training neighbors while limiting overall distribution shift |
| Cluster | One of 5 k-means clusters of the standard stimuli, held out in turn |
| OOD | 371 separate images shared by all five participants, with training on all 5,833 standard stimuli |

[Official splits](https://laion-fmri.hebartlab.com/train_test_splits.html)

## Prediction scores

Pearson r² is the squared voxel-wise correlation. OLS R² is 1 − SSE/SST evaluated on the fixed predictions. We averaged voxels equally, then the five folds equally within each person for Random and Cluster, and finally the five participants equally. [Participant scores](participants.csv) · [All 60 splits](folds.csv)

| Mean across participants | Random | Tau | Cluster | OOD |
|---|---:|---:|---:|---:|
| Pearson r² / OLS R² | 0.1762 / 0.1704 | 0.1739 / 0.1674 | 0.1165 / 0.0893 | 0.1740 / 0.1317 |

The paired changes below use Random as the reference. Two-sided exact tests enumerate 32 sign assignments across five participants, so the smallest attainable exact p is 0.0625. Holm correction covers six contrasts, and the confidence intervals are unadjusted paired t intervals (df = 4). All corrected p-values exceeded 0.05. The Tau and OOD Pearson r² intervals leave room for differences in either direction. [Contrast results](contrasts.csv)

| Metric | Condition | Mean difference | 95% CI | Participants with scores above Random | Exact p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| Pearson r² | Tau | −0.0024 | [−0.0050, +0.0003] | 1/5 | 0.1250 | 0.375 |
| Pearson r² | Cluster | −0.0597 | [−0.0698, −0.0496] | 0/5 | 0.0625 | 0.375 |
| Pearson r² | OOD | −0.0022 | [−0.0152, +0.0108] | 2/5 | 0.6250 | 0.625 |
| OLS R² | Tau | −0.0030 | [−0.0052, −0.0008] | 0/5 | 0.0625 | 0.375 |
| OLS R² | Cluster | −0.0811 | [−0.0954, −0.0668] | 0/5 | 0.0625 | 0.375 |
| OLS R² | OOD | −0.0386 | [−0.0569, −0.0203] | 0/5 | 0.0625 | 0.375 |

![Split scores and within-participant differences from Random](generalization.png)

Points show individuals and diamonds show group means. The lower panels show the paired differences and 95% CIs. [Vector PDF](generalization.pdf)

## Cluster holdout

All 25 Cluster folds scored below their participant's Random mean, including the 5 trained on more images. Training sets contained 4,298–5,231 images for Cluster and 4,666–4,667 for Random. Weighting Cluster folds by test-set size gave 0.1159 / 0.0884.

| Diagnostic | Random | Tau | Cluster |
|---|---:|---:|---:|
| Mean nearest-training-image cosine in released CLIP ViT-H/14 space | 0.6404 | 0.5872 | 0.5810 |
| Mean test response variance | 0.3104 | 0.3115 | 0.2914 |

Tau and Cluster had similar nearest-neighbor similarities, but scores dropped farther with Cluster. The design leaves the separate contributions of feature coverage, response range, and measurement reliability unresolved.

## OOD error and stimulus types

For fixed predictions, r² − R² = b² + (q − r)². Here r is signed Pearson correlation, q is the predicted-to-measured SD ratio, and b is signed mean prediction error divided by the measured SD.

The mean gap rose from 0.0059 in Random to 0.0423 in OOD. Mean error accounted for 0.0322 (76.2%) of the OOD gap, with 0.0101 from the scale–correlation term. Mean signed OOD Pearson r was +0.3801. The decomposition quantifies the mean error, leaving its source open. Recomputed test-only voxel vectors matched the stored values within absolute and relative tolerances of 0.00002 each.

![Participant distributions of both scores by OOD stimulus type](ood_types.png)

Mean OLS R² was negative for Gabor, both illusion types, and shape in all five participants. Estimates by type are exploratory, particularly for types with 8–10 images. The pooled score includes variation between types. [Type-wise values and decomposition](ood_types.csv) · [Vector PDF](ood_types.pdf)

## Scope and replay

The replication readouts used 4,712 unique training images and 641 shared test images (Pearson r² 0.2159–0.2829, mean 0.2571). Comparing those scores with the official splits mixes changes in test composition, repetitions, and normalization. OOD and Random differ in both training size and test composition. [Replication design](../replication-protocol.md) · [ROI analysis](roi/README.md) · [Paper-scale Table 1](../generation_audit/paper_scale/results.md)

From the project root, run `python -m laion_pipeline.generalization_analysis <new_output_directory>` in the braindive environment. The command reads archived inputs and uses CUDA only for OOD test inference.

[Original BrainDiVE paper](https://arxiv.org/pdf/2306.03089)

[Full tables and diagnostics](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generalization/README.md)
