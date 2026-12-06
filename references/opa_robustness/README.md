# Robustness of the measured OPA interaction

The prespecified OOD H3 was +0.275 normalized beta units [0.189, 0.361], positive in 5/5 participants (exact p = .0625, H1–H3 Holm p = .1875). Individual effects were +0.299, +0.318, +0.326, +0.275, and +0.156. The mean indoor-minus-nature effect was +0.103 in posterior OPA and −0.171 in anterior OPA. We specified the exploratory checks after observing H3. [H1–H3 plan](../submission_audit/analysis-plan.md) · [Exploratory specification](specification.md)

## Outcome and stimuli

For each fLoc place-localized OPA parcel at z > 2, we fit two clusters to normalized readout weights and named them by native centroid y. We verified the reconstructed masks and checkpoint hashes against the archive. Each participant's 4,712 unique training IDs were disjoint from the 1,492 shared stimuli, including all 371 OOD images.

H3 is the indoor minus outdoor-nature difference in measured posterior-minus-anterior betas. Cue assignment required at least two mentions in five human captions. We kept images with exactly one cue, required five images per group, and used training trials for session normalization.

| Shared image distribution | Indoor / outdoor nature | H3 mean [individual 95% participant CI] | Positive participants | Holm p |
|---|---:|---:|---:|---:|
| LAION | 22 / 14 | +0.072 [0.054, 0.090] | 5/5 | .5625 |
| NSD source within LAION-fMRI | 23 / 8 | +0.245 [0.114, 0.375] | 5/5 | .5625 |
| THINGSplus | 7 / 2 | Below eligibility floor | — | — |
| OOD | 11 / 12 | +0.275 [0.189, 0.361] | 5/5 | .1875 |

The same five participants contribute to each source. Differences across sources reflect both stimulus composition and response magnitude. The primary and reference Holm families have three and nine slots, respectively. Unavailable estimates enter the adjustment as p = 1 only. OOD H1 and H2 were unavailable because the face cue had one image. [All H1–H3 results](../submission_audit/results/contrasts.csv)

## Uncertainty over images and participants

![Participant effects and conditional image-sampling intervals](results/participants.png)

We used 10,000 stratified bootstrap draws of 11 indoor and 12 outdoor-nature images, with the same draws across participants. The 95% interval over images was [0.132, 0.424] for the fixed group and [−0.040, 0.365] for Sub-07. [Intervals](results/image_ci.csv) · [Vector PDF](results/participants.pdf)

![OPA contrast by image distribution](results/distributions.png)

The distribution figure holds the selected images fixed and uses unadjusted participant t intervals, which assume approximate normality. The separate two-sided sign-flip test has a minimum p of 2/32 with five participants. Each interval conditions on either the people or the images already in the study. [Vector PDF](results/distributions.pdf)

## Influence of participants, images, and captions

Removing one participant at a time gave five four-person means from +0.262 to +0.304. The subsets overlap. Dropping one selected image at a time across all five participants gave 23 group means from +0.233 to +0.307, with every individual estimate still positive. A compositional bias shared across images can survive these deletions. [Deletion effects](results/leave_one.csv)

| Required mentions in OOD captions | Indoor / outdoor nature | H3 |
|---|---:|---:|
| ≥1 | 26 / 23 | +0.153 (5/5 positive) |
| ≥2 | 11 / 12 | +0.275 |
| ≥3 | 4 / 5 | Below eligibility floor |
| ≥4 | 1 / 4 | Below eligibility floor |
| ≥5 | 0 / 1 | Below eligibility floor |

Relaxing the caption rule preserved the direction and reduced the effect. The three stricter OOD rules failed the original minimum. In LAION, the ≥3 estimate was +0.002 (12/9 images), down from +0.072 at ≥2. [Caption thresholds](results/thresholds.csv)

## Hemispheres, beta scaling, and repeats

| Check | OOD H3 |
|---|---|
| Hemisphere | Left +0.252, right +0.291, equal hemisphere weight +0.271. All positive in 5/5. |
| Equal voxel count | +0.275, positive in 5/5. Draws match each participant's smaller cluster (163–448 voxels per side). |
| Beta normalization | Unscaled TYPED +0.300, train-mean centered +0.320, train-z primary +0.275. All positive in 5/5. |
| Alternate repeats | Presentations 1+3 gave +0.196 (4/5 positive) and 2+4 gave +0.353 (5/5). Sub-07 changed from −0.003 to +0.314. |

The voxel draws check count imbalance. Spatial dependence and cortical coverage can still differ. Unscaled and centered values are in ridge-shrunk beta units, and the primary values use training SD units. Signs are comparable across these scales. Split-half r for the image-level cluster contrast ranged from .151–.766 over the selected images and .369–.512 over all 371. The correlations describe repeat agreement for individual images. They provide no simple correction for H3. [Participant sensitivities](results/variations.csv) · [Repeat reliability](results/reliability.csv)

## Distance, visual descriptors, and scene subtypes

Participant-wise adjustment gave +0.243 (range +0.131 to +0.317, 5/5 positive). The covariates were the fraction of captions mentioning distance, mean luminance, RMS contrast, and mean adjacent-pixel absolute luminance difference. Design rank was 6/6 with 23 images and a condition-indicator VIF of 1.33. The indoor captions contained no distance mentions, limiting the comparison.

The equal-weight mean across curator subtypes with both cue groups was +0.317. Those subtypes were illusion-natural (1/4 images, +0.371), selfmade (2/3, +0.461), and unusual (1/5, +0.119). They cover 16/23 images and estimate a within-subtype contrast with small groups. Six indoor images were in relations, which had no outdoor-nature control. Sub-07's unusual contrast was −0.033.

## Reconstruction checks

We checked HDF5 voxel order against the released R²/HRF volumes. Reconstructed beta averages matched the archive with absolute and relative tolerances of 0.00002. All 23 selected images had four repeats. The single Sub-03 OOD image with three presentations fell outside the cue groups. Independent enumeration reproduced all estimable exact and Holm p-values. [Mask checks](results/masks.csv)

## Interpretation

The group sign persisted under deletions, hemisphere and count checks, and the reported adjustments. Magnitude depended on image eligibility, and an individual's sign could change between repeat halves. Indoor enclosure and outdoor natural content vary together, with little common support in the naturalness and distance cues. The available subtypes and pixel descriptors leave geometry, depth, and object composition entangled. Independent annotations could assess whether the same images support matched groups.

The subdivision was frozen from disjoint training image IDs. Voxel support and pretrained features still have shared dependencies. For shared LAION and OOD, predicted and measured cluster contrast correlations were r = .622–.766 and r = .542–.619, respectively.

H3 is partial evidence for the functional dissociation in existing LAION-fMRI responses to cue-defined groups. Original Fig. 6/8 also examine weight organization and highly ranked image content, and Table 4 measures observer choices. Human preference, neural responses to generated images, and homology to the NSD clusters require separate evidence. [Full replication audit](../submission_audit/README.md) · [Original paper](https://arxiv.org/pdf/2306.03089)

## Replay

From the project root in braindive, supply a new output directory. The replay runs on CPU. The stimulus index records image IDs, cues, subtype, pixel descriptors (128×128 displayed luminance), and the five measured contrasts for the full set without selecting examples. [Stimulus index](results/image_index.csv)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.opa_robustness references/opa_robustness/new_results
```

Codex assisted with the analyses, figures, and draft. Author validation and disclosure remain part of submission review.

[Frozen replication protocol](../replication-protocol.md) · [Behavioral protocol](../submission_audit/review-response.md) · [voxel draws](results/voxel_draws.csv) · [covariate overlap](results/covariates.csv) · [design diagnostics](results/design.csv) · [subtype support](results/subtypes.csv) · [repeat exceptions](results/repeat_exceptions.csv)

[Original study](https://doi.org/10.52202/075280-3310) · [Official template](https://docs.google.com/document/d/13Y4ogeLLi1Ih_VXSDonKNESsUk8d8hvYKGE_-_mysCw/edit) · [Submission instructions](https://re-vision-initiative.org/submission) · [Initiative scope](https://re-vision-initiative.org/replication)

[Full comparisons, checks, and methodological details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/opa_robustness/README.md)
