# Retinotopy of the frozen OPA clusters

Fitted pRF centre SD was smaller in posterior OPA in every participant and hemisphere. Posterior fits also had higher quality and coverage. The size gap narrowed after matching nearby voxels on paradigm and fit quality. We specified this exploratory analysis after H3. [Plan](protocol.md)

## Map alignment and coverage

The 3,778 voxels in the five frozen replication partitions matched their original native T1w coordinates to 0.000001 mm. Maximum grid-corner displacement was 0.000052 mm. All 65 NIfTIs matched their S3 ETags.

The released 1.778-mm maps sample the fitted 1.5-mm DN model by nearest neighbor. The winning paradigm needs extrapolated R²cv ≥ .15 and a centre inside its stimulated field. [Inputs](results/inputs.csv) · [Official methods](https://laion-fmri.hebartlab.com/retinotopy.html)

| Frozen cluster | All voxels | No unfiltered DN winner | Fit available, excluded by release filter | Jointly valid | Pooled coverage |
|---|---:|---:|---:|---:|---:|
| Posterior | 1,791 | 75 | 272 | 1,444 | 80.6% |
| Anterior | 1,987 | 298 | 521 | 1,168 | 58.8% |

All 20 participant–hemisphere–cluster cells were estimable with 38–253 voxels each. Coverage pools voxels across cells. The two categories of missingness indicate where fits were lost. Their causes could include low signal or other fit failures.

## Posterior minus anterior

We compared cluster medians for eccentricity, excitatory Gaussian centre SD, and fit measures within each hemisphere. The lower-field measure is mean −sin(polar angle). Hemisphere contrasts receive equal weight within participant, and participants receive equal weight in the group summary.

| Outcome | Mean paired difference [pointwise 95% t interval] | Positive participants | Exact two-sided p | Holm p |
|---|---:|---:|---:|---:|
| Eccentricity (°) | +0.160 [−0.826, +1.147] | 3/5 | .6875 | .6875 |
| Excitatory centre SD (°) | −0.872 [−1.475, −0.268] | 0/5 | .0625 | .3125 |
| Lower-field component | +.165 [−.061, +.391] | 4/5 | .1250 | .3125 |
| Extrapolated R²cv | +.157 [+.041, +.273] | 5/5 | .0625 | .3125 |
| Valid fraction (percentage points) | +20.9 [+4.4, +37.4] | 5/5 | .0625 | .3125 |

![Participant and hemisphere effects](results/contrasts.png)

Points show hemispheres and diamonds show the participant averages used for inference. Mean centre SD was 2.52° posterior and 3.39° anterior. Cross-half prediction scores averaged .410 and .256, and odd/even correlations averaged .500 and .349, respectively. [Participant effects](results/participants.csv) · [Group results](results/group.csv) · [Vector PDF](results/contrasts.pdf)

![Cluster visual-field directions and resultant lengths](results/polar.png)

Both clusters were predominantly contralateral. Vectors show circular mean direction in visual-field coordinates, with length indicating concentration. Eccentricity and angular differences were less consistent. [Hemisphere summaries](results/hemispheres.csv) · [Vector PDF](results/polar.pdf)

## Matching nearby voxels

| Comparison | Eligible units per hemisphere | Centre SD difference (°) | Eccentricity difference (°) | Lower-field difference |
|---|---|---:|---:|---:|
| All valid voxels | 38–253 per cluster | −0.872 | +0.160 | +.165 |
| Equal-sized clusters, 500 draws | 38–192 per cluster | −0.858 | +0.149 | +.166 |
| Spatially neighboring pairs | 17–62 pairs | −0.680 | −0.470 | −.033 |
| Neighbors matched on paradigm and R²cv | 9–46 pairs | −0.646 | −0.357 | −.020 |

Matching within 5.334 mm on winning paradigm and |ΔR²cv| ≤ .05 retained 277 disjoint pairs. The centre SD difference was −0.646° [−1.113, −0.179], negative in every participant mean and nine of ten hemispheres (Sub-05 right +0.014°). This estimate describes locally matched voxels with valid fits. Fit quality and missingness vary by cluster, and location effects and pRF test–retest reliability remain open. [Matching results](results/comparisons.csv)

## Scope

The exact tests use five independent participants (minimum two-sided p = .0625). The five endpoints were nonsignificant after Holm correction. pRF mapping and the semantic measurements come from separate runs in the same participants, sharing anatomy and the image-viewing encoder support with retinotopic EVC excluded.

The evidence concerns pRF estimates within these LAION-fMRI partitions. NSD correspondence, a shared anatomical boundary, and a spatial-scale account of indoor/outdoor selectivity would each require further evidence. Primary measured OOD H3 was +0.275 (exact p = .0625, Holm p = .1875).

## Replay

From the project root on the research host, use a new destination. CPU only.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' /venv/braindive/bin/python -B -m laion_pipeline.opa_retinotopy references/opa_retinotopy/replay
```

[Primary measured OOD H3](../opa_robustness/README.md)

[Release documentation at the audited commit](https://github.com/ViCCo-Group/LAION-fMRI/blob/cf5f97404f654410db75964210cefe5fa04f9d77/docs/source/retinotopy.rst) · [Official ROI definitions](https://laion-fmri.hebartlab.com/rois.html)

[Full comparisons, checks, and methodological details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/opa_retinotopy/README.md)
