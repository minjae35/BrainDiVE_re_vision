# Encoder generalization across LAION-fMRI splits

Holding out a CLIP feature cluster reduced both prediction scores in all five participants. On the 371 pooled OOD images, Pearson r² was close to Random (0.1740 vs 0.1762), while fixed-prediction OLS R² was lower (0.1317 vs 0.1704). These are predictions of measured higher-visual fMRI responses.

## Design and scores

We evaluated prespecified epoch 100 linear readouts on frozen OpenCLIP ViT-B/16 features. Session beta normalization used the training trials of each split. Repetitions stayed in the same partition and were averaged per image. Random partitions 5,833 standard stimuli into 5 folds. Cluster holds out each of 5 k-means clusters in turn. Tau reduces close training neighbors while limiting overall distribution shift. OOD trains on all 5,833 standard stimuli and tests on 371 separate images shared by all five participants. [Official splits](https://laion-fmri.hebartlab.com/train_test_splits.html)

Pearson r² measures the squared voxel-wise correlation. OLS R² is 1 − SSE/SST for the same predictions without test refitting. Scores weight voxels equally, then the five folds equally within person for Random and Cluster, and finally the five participants equally. [Participant scores](participants.csv) · [All 60 splits](folds.csv)

| Mean across participants | Random | Tau | Cluster | OOD |
|---|---:|---:|---:|---:|
| Pearson r² / OLS R² | 0.1762 / 0.1704 | 0.1739 / 0.1674 | 0.1165 / 0.0893 | 0.1740 / 0.1317 |

The table gives paired changes from Random. Two-sided exact tests enumerate 32 sign assignments. Holm correction covers six contrasts. Confidence intervals are unadjusted paired t intervals (df=4). With five participants, the minimum exact p is 0.0625. No contrast was significant after correction, and the small Tau and OOD Pearson r² differences do not establish equivalence. [Contrast results](contrasts.csv)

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

## Cluster and OOD diagnostics

All 25 Cluster folds scored below the corresponding Random mean, including the 5 with more training images. Cluster training sizes ranged from 4,298–5,231 versus 4,666–4,667 for Random. Weighting Cluster folds by test size gave 0.1159 / 0.0884. Nearest-training-image cosine similarity in released CLIP ViT-H/14 space averaged 0.6404, 0.5872, and 0.5810 for Random, Tau, and Cluster, respectively. The corresponding mean test response variances were 0.3104, 0.3115, and 0.2914. Tau's similarly reduced neighbor similarity suggests that nearest-neighbor distance alone is insufficient to explain the Cluster decline. Feature coverage, response range, and measurement reliability were not independently varied.

For fixed predictions, r² − R² = b² + (q − r)², where r is signed Pearson correlation, q is the predicted-to-measured SD ratio, and b is signed mean prediction error divided by measured SD. The mean gap was 0.0059 for Random and 0.0423 for OOD. Mean error accounted for 0.0322 (76.2%) of the OOD gap and scale–correlation mismatch for 0.0101. Mean signed OOD Pearson r was +0.3801. The decomposition does not identify the source of the mean error. Recomputed test-only voxel vectors matched stored values within absolute and relative tolerances of 0.00002 each.

![Participant distributions of both scores by OOD stimulus type](ood_types.png)

Gabor, both illusion types, and shape had negative mean OLS R² in all five participants. Type-wise estimates are exploratory, especially for types with 8–10 images. Pooled OOD scores also include between-type variation. [Type-wise values and decomposition](ood_types.csv) · [Vector PDF](ood_types.pdf)

## Scope and replay

The replication readouts used 4,712 unique training images and 641 shared test images (Pearson r² 0.2159–0.2829, mean 0.2571). The replication and official split scores differ in test composition, repetitions, and normalization, so their difference does not isolate a split effect. OOD and Random also change both training size and test composition. [Replication design](../replication-protocol.md) · [ROI analysis](roi/README.md) · [Separate paper-scale Table 1 comparison](../generation_audit/paper_scale/results.md)

From the project root, run `python -m laion_pipeline.generalization_analysis <new_output_directory>` in the braindive environment. The command reads archived inputs and uses CUDA only for OOD test inference.

[Original BrainDiVE paper](https://arxiv.org/pdf/2306.03089)

[Full tables and diagnostics](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generalization/README.md)
