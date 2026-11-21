# Robustness of the measured OPA interaction

The prespecified OOD H3 was +0.275 normalized beta units [0.189, 0.361], positive in 5/5 participants (exact p=.0625, H1–H3 Holm p=.1875). Participant effects were +0.299, +0.318, +0.326, +0.275, and +0.156. Mean indoor-minus-nature simple effects were +0.103 posterior and −0.171 anterior. Influence and sensitivity checks were specified after observing H3. They do not change the primary inference. [H1–H3 plan](../submission_audit/analysis-plan.md) · [Exploratory specification](specification.md)

## Outcome and stimuli

Two clusters in each fLoc place-localized OPA parcel (z>2) were learned from normalized readout weights and named by native centroid y. The fitted masks agreed with the archived masks and checkpoint hashes. The 4,712 unique training IDs per participant exclude all 1,492 shared stimuli, including the 371 OOD images. H3 compares measured posterior−anterior betas between indoor and outdoor-nature groups defined by at least two mentions in five human captions. We excluded images assigned to both or neither cue and required five images per group. Session normalization used training trials.

| Shared image distribution | Indoor / outdoor nature | H3 mean [individual 95% participant CI] | Positive participants | Holm p |
|---|---:|---:|---:|---:|
| LAION | 22 / 14 | +0.072 [0.054, 0.090] | 5/5 | .5625 |
| NSD source within LAION-fMRI | 23 / 8 | +0.245 [0.114, 0.375] | 5/5 | .5625 |
| THINGSplus | 7 / 2 | Below eligibility floor | — | — |
| OOD | 11 / 12 | +0.275 [0.189, 0.361] | 5/5 | .1875 |

The same five participants contribute to each source. Source contrasts combine changes in stimulus composition and response magnitude. The primary and reference Holm families have three and nine slots, respectively, with unavailable estimates contributing 1 to adjustment only. OOD H1 and H2 were unavailable because the face cue had one image. [All H1–H3 results](../submission_audit/results/contrasts.csv)

![Participant effects and conditional image-sampling intervals](results/participants.png)

Image-conditional 95% intervals use 10,000 stratified bootstrap draws of 11 indoor and 12 outdoor-nature images, with common draws across participants. The fixed-group interval was [0.132, 0.424] and Sub-07's was [−0.040, 0.365]. [Intervals](results/image_ci.csv) · [Vector PDF](results/participants.pdf)

![OPA contrast by image distribution](results/distributions.png)

The distribution figure uses unadjusted participant t intervals conditional on the selected images. The two-sided sign-flip test has 2/32 as its minimum p with five participants. The t interval assumes approximate normality and is not an inversion of that test. Neither interval describes uncertainty across both new images and new participants. [Vector PDF](results/distributions.pdf)

## Exploratory checks

| Check | Result | What changes the interpretation |
|---|---|---|
| Leave one participant out | Five four-person means +0.262 to +0.304 | No single participant determines the direction. Subsets share people and are not replications. |
| Leave one selected image out across all five people | 23 group means +0.233 to +0.307. Every individual estimate remained positive in all deletions. | Single-image influence is smaller than the effect. A shared compositional bias can survive all 23 deletions. |
| Caption threshold, OOD | ≥1: 26/23 images, +0.153 (5/5 positive); ≥2: 11/12, +0.275; ≥3: 4/5; ≥4: 1/4; ≥5: 0/1. Last three fail the original floor. | Greater caption consensus narrows the sample. The direction survives relaxation; magnitude depends on the definition. Tightening could not be tested on OOD. In LAION the ≥3 estimate falls to +0.002 (12/9 images), versus +0.072 at ≥2. |
| Hemisphere and ROI size | Left +0.252; right +0.291; equal hemisphere weight +0.271; equal voxel count +0.275. Each check positive in 5/5. | Sign persists within each hemisphere. Random subsets were matched to each person's smaller cluster (163–448 voxels/side). This checks count imbalance, not spatial autocorrelation or homologous cortical coverage. |
| Session normalization | Unscaled TYPED +0.300; train-mean centered +0.320; train-z primary +0.275. All positive in 5/5. | Raw/centered effects are in ridge-shrunk beta units; primary effects use train SD units. Compare directions across scales. |
| Alternate repeats | Presentations 1+3: +0.196 (4/5 positive); 2+4: +0.353 (5/5). Sub-07: −0.003 versus +0.314. | Direction is less stable at the individual level. Over the selected images, split-half r ranges .151–.766; over all 371, .369–.512. |
| Distance and low-level visual descriptors | Participant-wise linear adjustment gives +0.243 (range +0.131 to +0.317; 5/5 positive). | Fraction of captions mentioning distance, mean luminance, RMS contrast and mean adjacent-pixel absolute luminance difference. Design rank 6/6, 23 images, condition-indicator VIF 1.33. No distance mentions on the indoor side. The regression provides limited control. |
| Existing independent curator subtypes | Equal-weight within-subtype mean +0.317. Only illusion-natural (1/4 images, +0.371), selfmade (2/3, +0.461) and unusual (1/5, +0.119) contain both classes. | Covers 16/23 images, changes the estimand and rests on very small cells. Six indoor images are in relations with no outdoor-nature control. Sub-07's unusual contrast is −0.033. |

We verified HDF5 voxel order against released R²/HRF volumes and matched reconstructed beta averages to the archive with absolute and relative tolerances of 0.00002. All 23 selected images had four repeats. The single Sub-03 OOD image with three presentations was outside the cue groups. Split-half r concerns image-level cluster contrasts and does not provide a simple reliability correction for H3. Independent enumeration reproduced all estimable exact and Holm p-values. [Mask checks](results/masks.csv) · [Deletion effects](results/leave_one.csv) · [Caption thresholds](results/thresholds.csv) · [Participant sensitivities](results/variations.csv) · [Repeat reliability](results/reliability.csv)

## Interpretation

The sign survives single-participant and single-image deletion, hemisphere and count checks, and some adjusted comparisons. Magnitude depends on image eligibility, and individual repeat estimates can change sign. Indoor enclosure and outdoor natural content differ together. Caption mentions of naturalness and distance supply little common support. Coarse subtypes and pixel descriptors do not isolate geometry, depth, or object composition. Disjoint image IDs and frozen clusters protect against test-image fitting of the subdivision, while voxel support and pretrained features have shared dependencies. Independent stimulus annotations could assess whether matched groups exist.

The original Fig. 6/8 comparisons use weight organization and highly ranked image content. Shared-LAION and OOD predicted–measured contrast correlations were r=.622–.766 and r=.542–.619. Original Table 4 measures observer choices. H3 measures a relative response to cue-defined groups. The analyses support a partial functional replication and do not establish human preference, generated-image neural responses, or NSD cluster homology. [Full replication audit](../submission_audit/README.md) · [Original paper](https://arxiv.org/pdf/2306.03089)

## Replay

From the project root in braindive, supply a new output directory. CPU only. The [stimulus index](results/image_index.csv) includes image IDs, cues, subtype, pixel descriptors (128×128 displayed luminance), and the five measured contrasts. No examples were selected.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.opa_robustness references/opa_robustness/new_results
```

Codex assisted with the analyses, figures, and draft. Author validation and disclosure remain part of submission review.

[Frozen replication protocol](../replication-protocol.md) · [Behavioral protocol](../submission_audit/review-response.md) · [voxel draws](results/voxel_draws.csv) · [covariate overlap](results/covariates.csv) · [design diagnostics](results/design.csv) · [subtype support](results/subtypes.csv) · [repeat exceptions](results/repeat_exceptions.csv)

[Original study](https://doi.org/10.52202/075280-3310) · [Official template](https://docs.google.com/document/d/13Y4ogeLLi1Ih_VXSDonKNESsUk8d8hvYKGE_-_mysCw/edit) · [Submission instructions](https://re-vision-initiative.org/submission) · [Initiative scope](https://re-vision-initiative.org/replication)

[Full comparisons, checks, and methodological details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/opa_robustness/README.md)
