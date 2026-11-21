# Retinotopy of the frozen OPA weight clusters

In separate retinotopy runs, the fitted pRF centre SD was smaller in posterior than anterior OPA in every participant and hemisphere. Posterior fits had higher quality and better voxel coverage. The size difference persisted where voxels could be matched locally. Eccentricity and angular preference were less consistent. This exploratory supplement characterizes the frozen clusters' visual-field properties. The mechanism of their semantic responses remains unresolved.

## Measurements and alignment

We used the five original replication-checkpoint partitions, fixed before pRF extraction. All 3,778 columns matched saved membership and native T1w coordinates to 0.000001 mm. Each volume matched the beta reference in shape, with a maximum displacement of 0.000052 mm across the eight corners. Hemisphere followed native T1w x sign. Comparisons used individual grids without intersubject registration or new fits. The local MD5 digests matched the public S3 ETags for all 65 compressed NIfTIs. The manifest records SHA-256 digests. [Analysis plan](protocol.md) · [Input manifest](results/inputs.csv)

We used the released 1.778-mm nearest-neighbor sampling of the 1.5-mm volumetric DN model with fitted HRF. At each voxel the filtered best map selects a winning stimulated paradigm (standard, corners or foveal), subject to extrapolated cross-validated fit quality of at least .15 and a centre inside that paradigm’s stimulated field. Eccentricity is distance from fixation. Size is the Gaussian SD of the excitatory centre, in degrees of visual angle. Polar angle starts at the right horizontal meridian and increases counterclockwise. Quality measures include in-sample R², full-fit extrapolated R²cv, measured cross-half prediction score and the odd/even data correlation (noise ceiling). We read the last two from the paradigm actually selected in the filtered map. Sub-06’s corners fit uses one corners session. [Official retinotopy methods](https://laion-fmri.hebartlab.com/retinotopy.html) · [Release documentation at the audited commit](https://github.com/ViCCo-Group/LAION-fMRI/blob/cf5f97404f654410db75964210cefe5fa04f9d77/docs/source/retinotopy.rst)

| Frozen cluster | All voxels | No unfiltered DN winner | Fit available, excluded by release filter | Jointly valid | Pooled coverage |
|---|---:|---:|---:|---:|---:|
| Posterior | 1,791 | 75 | 272 | 1,444 | 80.6% |
| Anterior | 1,987 | 298 | 521 | 1,168 | 58.8% |

All 20 participant–hemisphere–cluster cells were estimable (38–253 voxels). Filtered winners had all five fitted parameters and the corresponding half-fit and noise-ceiling values, with no missing map files or additional incomplete rows. A missing DN winner may indicate inadequate signal or failure in an earlier fitting stage. The release filter combines quality and stimulated-field criteria, whose contributions cannot be separated from these counts. Pooled coverage is voxel-weighted. Group effects weight participants and hemispheres equally. [Cell counts, coverage, winning paradigms and raw parameter summaries](results/hemispheres.csv)

## Results

Differences are posterior minus anterior. Within each cluster and hemisphere we used medians for eccentricity, centre SD and fit scores. The lower-field component is the mean of −sin(angle), positive toward the lower field. The participant effect is the average of the left and right differences.

| Participant | SD left (°) | SD right (°) | Eccentricity (°) | Lower-field component | R²cv | Coverage difference (percentage points) |
|---|---:|---:|---:|---:|---:|---:|
| Sub-01 | −1.013 | −1.413 | −0.143 | +.092 | +.265 | +21.0 |
| Sub-03 | −1.251 | −1.319 | +0.455 | +.145 | +.077 | +16.8 |
| Sub-05 | −0.185 | −0.402 | +1.261 | +.215 | +.072 | +4.5 |
| Sub-06 | −0.579 | −1.772 | −0.905 | +.434 | +.121 | +20.7 |
| Sub-07 | −0.575 | −0.208 | +0.135 | −.062 | +.249 | +41.4 |

| Outcome | Mean paired difference [pointwise 95% t interval] | Positive participants | Exact two-sided p | Holm p |
|---|---:|---:|---:|---:|
| Eccentricity (°) | +0.160 [−0.826, +1.147] | 3/5 | .6875 | .6875 |
| Excitatory centre SD (°) | −0.872 [−1.475, −0.268] | 0/5 | .0625 | .3125 |
| Lower-field component | +.165 [−.061, +.391] | 4/5 | .1250 | .3125 |
| Extrapolated R²cv | +.157 [+.041, +.273] | 5/5 | .0625 | .3125 |
| Valid fraction (percentage points) | +20.9 [+4.4, +37.4] | 5/5 | .0625 | .3125 |

![Participant and hemisphere effects](results/contrasts.png)

**Figure 1.** Points show left and right hemisphere contrasts within each participant. Diamonds give the participant averages used for inference. The group mean centre SD was 2.52° in posterior and 3.39° in anterior OPA, averaging the ten cell medians separately per cluster. Under the same weighting, in-sample R² was .572 versus .420, extrapolated R²cv .550 versus .394, measured cross-half score .410 versus .256 and odd/even data correlation .500 versus .349. The winning paradigm was usually standard (1,304/1,444 posterior and 1,031/1,168 anterior). [Vector figure](results/contrasts.pdf) · [Participant effects](results/participants.csv) · [Group estimates](results/group.csv)

![Cluster visual-field directions and resultant lengths](results/polar.png)

**Figure 2.** Each vector's angle is the circular mean in physical visual-field coordinates. Its length is directional concentration (0–1). Left cortex points predominantly to the right visual field and right cortex to the left in all five participants and both clusters. Resultant lengths ranged from .44 to .88. No linear averaging across the 0°/360° boundary or across opposite hemispheres was used. The lower-field difference was positive in 7/10 hemispheres. The results do not establish a consistent eccentricity or polar-angle separation. [Vector figure](results/polar.pdf) · [Angles, concentration and hemisphere contrasts](results/hemispheres.csv)

## Could size, location or measurement quality explain the contrasts?

| Comparison | Eligible units per hemisphere | Centre SD difference (°) | Eccentricity difference (°) | Lower-field difference |
|---|---|---:|---:|---:|
| All valid voxels | 38–253 per cluster | −0.872 | +0.160 | +.165 |
| Equal-sized clusters, 500 draws | 38–192 per cluster | −0.858 | +0.149 | +.166 |
| Spatially neighboring pairs | 17–62 pairs | −0.680 | −0.470 | −.033 |
| Neighbors matched on paradigm and R²cv | 9–46 pairs | −0.646 | −0.357 | −.020 |

Equalizing voxel counts had little effect on the size contrast. The original posterior centroids lay 0.62–9.44 mm behind the anterior centroids within hemisphere. Matching within 5.334 mm attenuated the size contrast and changed the angular difference. With an additional common winning paradigm and |ΔR²cv| ≤ .05, 277 disjoint pairs remained across the ten hemispheres. The size contrast remained negative in all five participant means and nine of ten hemispheres (Sub-05 right, +0.014°). The paired size difference among these local comparisons was −0.646° [−1.113, −0.179], descriptive participant t interval. The mean R²cv difference approached zero by construction. The angular contrast was close to zero under both matching rules. [Matching counts, distances and contrasts](results/comparisons.csv)

Counterparts are concentrated near cluster boundaries. Native volume distance can also join voxels on different cortical banks. Matching changes the population of voxels under comparison and leaves residual spatial differences. Quality matching among retained fits cannot recover the pRF properties of failed voxels, establish the test–retest reliability of the size parameter, or exclude differences in fit bias, eccentricity or cortical topography. In particular, Sub-07 contributed only 38 valid left-anterior voxels out of 123. Sub-06’s right-anterior coverage was 75/207. Fitting quality and coverage are substantive asymmetries as well as limitations on interpretation.

## Bearing on BrainDiVE and re:vision

The cluster labels came from frozen image-viewing readout weights. The pRF response measurements came from separate retinotopy runs. The analyses share participants, anatomy and a selected cortical territory. The encoder support used an image-viewing responsiveness mask and excluded retinotopically defined EVC. The posterior label itself follows the native anterior–posterior centroid ordering. Consequently, a size gradient compatible with the partition does not demonstrate two discrete cortical areas, homology to the original NSD clusters, or semantic specialization independent of location. [Official ROI definitions](https://laion-fmri.hebartlab.com/rois.html)

Inference uses five independent participants. Hemispheres, neighboring voxels, and repeat subsamples add no population degrees of freedom. Pointwise t intervals assume approximately normal participant differences and condition on these maps and filters. Exact two-sided sign-flip tests assume sign exchangeability and have a minimum p=.0625 with five participants. None of the five exploratory endpoints passed Holm correction. Retinotopy was acquired separately from the semantic measurements, and the question was chosen after observing H3.

Report the smaller posterior centre SD alongside higher posterior fit quality, differential missingness, and attenuation after spatial matching. Spatial scale is a possible alternative interpretation. These data do not measure scene depth, show that pRF size explains indoor/outdoor responses, or resolve the five unestimable Cluster folds. The primary measured OOD H3 remains +0.275, exact p=.0625, Holm p=.1875. Replication and generalization remain partial. [Existing submission report and primary results](../final_report/README.md)

To reproduce on the research host, run from the project root with a new output directory. CPU only.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' /venv/braindive/bin/python -B -m laion_pipeline.opa_retinotopy references/opa_retinotopy/replay
```
