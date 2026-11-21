# Retinotopy of the frozen OPA clusters

Posterior OPA had smaller fitted pRF centre SD in every participant and hemisphere. Posterior fits also had higher quality and better coverage. The size contrast persisted after local matching, with a smaller magnitude. The analysis was specified after H3 and is exploratory. [Plan](protocol.md)

## Data and estimates

The 3,778 voxels in the five frozen replication partitions matched their original native T1w coordinates to 0.000001 mm. The maximum grid-corner displacement was 0.000052 mm. All 65 NIfTIs matched their S3 ETags. The released 1.778-mm maps sample the fitted 1.5-mm DN model by nearest neighbor. The winning paradigm must meet extrapolated R²cv ≥.15 and place its centre within its stimulated field. We compared cluster medians (eccentricity, excitatory Gaussian centre SD, and fit measures) within each hemisphere, then averaged hemispheres within each participant. The lower-field metric is mean −sin(polar angle). [Inputs](results/inputs.csv) · [Official methods](https://laion-fmri.hebartlab.com/retinotopy.html)

| Frozen cluster | All voxels | No unfiltered DN winner | Fit available, excluded by release filter | Jointly valid | Pooled coverage |
|---|---:|---:|---:|---:|---:|
| Posterior | 1,791 | 75 | 272 | 1,444 | 80.6% |
| Anterior | 1,987 | 298 | 521 | 1,168 | 58.8% |

All 20 participant–hemisphere–cluster cells were estimable (38–253 voxels). Coverage pools voxels. Inferential summaries weight hemispheres and participants equally. Missing DN winners and release-filter exclusions do not distinguish low signal from other fit failures.

| Outcome | Mean paired difference [pointwise 95% t interval] | Positive participants | Exact two-sided p | Holm p |
|---|---:|---:|---:|---:|
| Eccentricity (°) | +0.160 [−0.826, +1.147] | 3/5 | .6875 | .6875 |
| Excitatory centre SD (°) | −0.872 [−1.475, −0.268] | 0/5 | .0625 | .3125 |
| Lower-field component | +.165 [−.061, +.391] | 4/5 | .1250 | .3125 |
| Extrapolated R²cv | +.157 [+.041, +.273] | 5/5 | .0625 | .3125 |
| Valid fraction (percentage points) | +20.9 [+4.4, +37.4] | 5/5 | .0625 | .3125 |

![Participant and hemisphere effects](results/contrasts.png)

Points show hemispheres and diamonds the participant averages used for inference. Mean centre SD was 2.52° posterior versus 3.39° anterior. Cross-half prediction scores averaged .410 vs .256, and odd/even correlations .500 vs .349. [Participant effects](results/participants.csv) · [Group results](results/group.csv) · [Vector PDF](results/contrasts.pdf)

![Cluster visual-field directions and resultant lengths](results/polar.png)

Polar angles use circular means in visual-field coordinates, with vector length showing concentration. Both clusters were predominantly contralateral. Eccentricity and angular differences were less consistent. [Hemisphere summaries](results/hemispheres.csv) · [Vector PDF](results/polar.pdf)

## Sensitivity and scope

| Comparison | Eligible units per hemisphere | Centre SD difference (°) | Eccentricity difference (°) | Lower-field difference |
|---|---|---:|---:|---:|
| All valid voxels | 38–253 per cluster | −0.872 | +0.160 | +.165 |
| Equal-sized clusters, 500 draws | 38–192 per cluster | −0.858 | +0.149 | +.166 |
| Spatially neighboring pairs | 17–62 pairs | −0.680 | −0.470 | −.033 |
| Neighbors matched on paradigm and R²cv | 9–46 pairs | −0.646 | −0.357 | −.020 |

Matching within 5.334 mm on winning paradigm and |ΔR²cv| ≤ .05 retained 277 disjoint pairs. The centre SD difference was −0.646° [−1.113, −0.179], negative in every participant mean and nine of ten hemispheres (Sub-05 right +0.014°). Matching changes the sampled voxel population. It does not recover failed fits, control all location effects, or establish pRF test–retest reliability. Quality and missingness differ by cluster. [Matching results](results/comparisons.csv)

The exact tests use five independent participants (minimum two-sided p=.0625). None of the five endpoints survived Holm correction. The pRF runs are separate from the semantic measurements. The analyses share participants, anatomy, and the image-viewing-defined encoder support with retinotopic EVC excluded. The result does not identify the NSD clusters, establish a shared anatomical boundary, or show that spatial scale explains indoor/outdoor selection. Primary measured OOD H3 remains +0.275, exact p=.0625, Holm p=.1875.

## Replay

From the project root on the research host, use a new destination. CPU only.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' /venv/braindive/bin/python -B -m laion_pipeline.opa_retinotopy references/opa_retinotopy/replay
```

[Primary measured OOD H3](../opa_robustness/README.md)

[Release documentation at the audited commit](https://github.com/ViCCo-Group/LAION-fMRI/blob/cf5f97404f654410db75964210cefe5fa04f9d77/docs/source/retinotopy.rst) · [Official ROI definitions](https://laion-fmri.hebartlab.com/rois.html)

[Full comparisons, checks, and methodological details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/opa_retinotopy/README.md)
