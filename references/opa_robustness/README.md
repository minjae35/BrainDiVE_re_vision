# Report: Brain Diffusion for Visual Exploration — OPA replication and generalization

This report examines OPA in Luo, Henderson, Wehbe & Tarr, NeurIPS 2023. The accompanying audit covers the other BrainDiVE findings. [Original study](https://doi.org/10.52202/075280-3310) · [Paper and supplement](https://arxiv.org/pdf/2306.03089) · [Full replication audit](../submission_audit/README.md)

The authors must complete names, affiliations, conflicts of interest, correspondence, and any Facilitator Award nomination. This draft follows the public final-report template. [Official template](https://docs.google.com/document/d/13Y4ogeLLi1Ih_VXSDonKNESsUk8d8hvYKGE_-_mysCw/edit) · [Submission instructions](https://re-vision-initiative.org/submission)

## Main findings of the original study and methods

BrainDiVE reported two clusters of OPA encoder weights with a relatively consistent anterior–posterior organization. Among highly activating images, one cluster favored indoor, geometric scenes and the other natural, distant scenes in observer comparisons. LAION-fMRI provides independent participants and image-viewing measurements. Our native-space OPA is the place-localized (z>2) OPA parcel intersected with the higher-visual encoder mask. Each participant's normalized voxel weight vectors were clustered before stimulus generation. Native centroid y was used to name the clusters. A one-to-one homology with NSD cluster 1 or 2 has no independent registration or functional alignment test. [Frozen replication protocol](../replication-protocol.md)

For each shared image we measured the mean posterior minus mean anterior beta. H3 is the difference of this quantity between images whose human descriptions mention indoor cues and images whose descriptions mention outdoor-nature cues. Each image has five released human captions; at least two mentions and exclusive membership were required, with at least five images per side. The official OOD stimuli form the primary domain. Session means and scales used only official training trials. The original H1–H3 rules were fixed before joining the caption groups to beta, after earlier encoder and retrieval analyses were known. The current influence, reliability and covariate checks were specified **after** observing H3 and are exploratory. [Original H1–H3 plan](../submission_audit/analysis-plan.md) · [Exploratory specification](specification.md)

## Results of the replication

| Original endpoint | LAION-fMRI comparison | Replication judgement |
|---|---|---|
| Fig. 6 / S.24. Spatial organization of two weight clusters | Two weight-defined sets recoverable in 5/5 participants. Previously reported within-hemisphere probability of y-ordering spans 0.494–0.940. Centroid ordering is imposed by the naming rule. | **Partially**. The partition procedure transferred. A shared anatomical boundary and identity with named NSD clusters are **unclear**. |
| Fig. 8 / S.25–S.26. Top measured natural and encoder-ranked generated images | Scene-related semantic differences were present in retrieval and generation. In generated images, posterior minus anterior mean CoCa cosine differences were +0.0092 indoor, −0.0074 natural, −0.0192 distant, +0.0033 angular. In top measured natural retrieval the angular difference was −0.0042. All four generated-attribute Holm p=.25. | **Partially** for image content. Angular direction did not reproduce consistently across natural retrieval and generation. Generated-image ranks are predictions of the guiding model. |
| Table 4 / S.7. Observers' relative preferences across panels | In the four original NSD participants, 85–90% of responses assigned the generated indoor attribute to cluster 1; 83–91% assigned natural and 88–97% assigned far-away to cluster 2. The original also reported ties implicitly and observer SEMs in S.7. No comparable new human choice frequencies exist. | **Unclear / untested**. CoCa differences, neural interaction betas and observer choice percentages measure different outcomes. |
| Independent functional test extending Fig. 6/8 | The imagewise predicted and measured posterior−anterior contrasts correlated on 641 shared LAION images (participant r=.622–.766), and on 371 OOD images (r=.542–.619). The semantic H3 endpoint below uses measured beta and independent stimulus descriptions. | **Partially** for functional generalization. Positive prediction–measurement correlation alone does not identify the feature driving the contrast. |

## Results of the generalization

The prespecified OOD interaction was +0.275 in normalized beta units (five participant effects +0.299, +0.318, +0.326, +0.275, +0.156). The unadjusted participant t interval was [0.189, 0.361], with two-sided exact p=.0625 and H1–H3 Holm p=.1875. Mean indoor-minus-nature simple effects were +0.103 in posterior OPA and −0.171 in anterior OPA. A positive interaction allows same-sign subregion effects in individual participants.

| Shared image distribution | Indoor / outdoor nature | H3 mean [individual 95% participant CI] | Positive participants | Holm p |
|---|---:|---:|---:|---:|
| LAION | 22 / 14 | +0.072 [0.054, 0.090] | 5/5 | .5625 |
| NSD source within LAION-fMRI | 23 / 8 | +0.245 [0.114, 0.375] | 5/5 | .5625 |
| THINGSplus | 7 / 2 | Below eligibility floor | — | — |
| OOD | 11 / 12 | +0.275 [0.189, 0.361] | 5/5 | .1875 |

The interaction had the same direction in all three estimable sources, with different magnitudes. The same five participants saw stimuli with different compositions across sources, so the contrasts cannot isolate a causal distribution effect. The reference and OOD Holm families contain nine and three slots, respectively. Unavailable cells enter adjustment only, as 1. The OOD face-cue group contained one image, so H1 and H2 did not meet the eligibility floor. [All H1–H3 outcomes](../submission_audit/results/contrasts.csv)

![Participant effects and conditional image-sampling intervals](results/participants.png)

**Figure 1.** Percentile 95% intervals from 10,000 resamples of the 11 indoor and 12 outdoor-nature images within class. The same draws apply to all observers, preserving dependence on shared stimuli. The last row conditions on these five participants. Per-person population p values do not apply to this participant-level design. [Vector PDF](results/participants.pdf) · [Interval values](results/image_ci.csv)

![OPA contrast by image distribution](results/distributions.png)

**Figure 2.** Dots denote participants. Diamonds and whiskers show equal-participant means and unadjusted t intervals across the five people, conditional on each source's selected images. Counts below each source are the two image-group sizes. These are not the image intervals in Figure 1. [Vector PDF](results/distributions.pdf)

### Exploratory robustness and sensitivity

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

**Measurement and mask checks.** For each participant the archived mask manifest and checkpoint hash matched. Refitting the original two-component mixture to normalized weights reproduced the partition exactly, up to label exchange. The recorded 4,712 training image IDs per person match the metadata-defined unique pool and exclude all 1,492 shared images, including all 371 OOD stimuli. Hemisphere strata use the native RAS x sign in lateral OPA. For repeat reconstruction we matched the HDF5 voxel order to the released R²/HRF volumes, checked a trial volume in every session, and reconciled the re-averaged standardized ROI voxels to the archived OOD beta matrix (absolute and relative tolerances 0.00002). One Sub-03 OOD image had three recorded presentations, as in the cache; it lies outside the H3 groups. All 23 selected stimuli had four. Split-half r measures reproducibility of imagewise cluster contrasts, not the reliability of the group interaction itself. It cannot identify a noise-free effect by simple division. [Masks and counts](results/masks.csv) · [Paired influence estimates](results/leave_one.csv) · [All thresholds](results/thresholds.csv) · [Participant sensitivities](results/variations.csv) · [Repeat reliability](results/reliability.csv)

Independent enumeration of negative-sign subsets reproduced all estimable H1–H3 p-values. Closed testing of the Bonferroni intersections reproduced Holm values, including reserved unavailable slots. For OOD H3, both all-equal-sign assignments were the most extreme of 32, giving 2/32. Under sign exchangeability, a two-sided test with five participants cannot attain .05. The unadjusted paired t interval estimates a population mean conditional on these images and assumes approximately normal participant effects. It is not an inversion of the exact test. The stratified image bootstrap interval is [0.132, 0.424] for the fixed group and [−0.040, 0.365] for Sub-07. It assumes exchangeability within the observed cue groups. Neither approach covers new participants and new images jointly. Shared images, repeats, voxels, and caption writers do not increase the independent fMRI sample.

## Conclusion and limitations

The OPA finding is partially supported. The two model-defined sets differed in their measured relative responses to these caption-defined groups, with the same sign in all five participants in the primary analysis. The direction survived participant and image deletions and voxel-count matching. Magnitude depended on image eligibility, repeat-half estimates diverged, and the prespecified exact test was nonsignificant. Indoor specificity, a shared anatomical boundary, neural responses to generated images, and replicated observer preference remain unestablished.

The contrast combines enclosure with outdoor natural content. Direct naturalness terms are rare (mean caption fraction 0 vs .017), and neither group contains built/artificial terms. Naturalness words come from the same descriptions used for selection and contribute little independent information. Distance mentions (0 vs .067) have limited overlap. Pixel contrast and edge density are incomplete proxies for complexity, depth, objects, and perspective. Curator subtypes provide coarse independent labels. Unmeasured content and subtype composition could explain some or all of the effect. The disjoint image IDs and fixed masks prevent fitting clusters on test images, while participants, acquisition, dataset-wide voxel support, and pretrained visual features are shared.

**Before review, in order of priority.**

1. Keep the 23-image estimand, all exclusions, nonsignificant primary test, repeat instability and representation of subtypes visible in the main results. Identifying a specific scene property would require overlapping combinations of indoor/outdoor, natural/built and near/far stimuli. Independent blinded coding of the existing 371 images could establish whether such support exists. Prior estimate for three coders: 14–28 observer-hours, USD 250–501 direct compensation, no GPU; obtain institutional determination before new ratings. If overlap is insufficient, retain the narrower claim.
2. Complete the author declarations and independently verify sample construction, cluster naming, submitted files and applicability to the accepted proposal. The public guidance focuses on fMRI-related findings and excludes a blanket requirement to replicate exclusively behavioral findings. No universal requirement for new human ratings appears in the public template. BrainDiVE Table 4 itself is a behavioral endpoint; a claim to reproduce it requires comparable blinded judgments. If that specific claim is important, use the separate approved-stage plan for the existing images. [Initiative scope](https://re-vision-initiative.org/replication) · [Behavioral protocol](../submission_audit/review-response.md)
3. Preserve the figure/table distinctions in the abstract and adjudication. Generated-image illustrations or additional encoder fits cannot resolve the semantic confound or participant-level uncertainty. No new training, generation or collection of human responses was used.

## Supplementary material and AI usage

The [stimulus index](results/image_index.csv) contains all shared image IDs and indices, source, indoor/nature caption counts (I/N), distance/natural/built word fractions, OOD subtype, the three pixel descriptors for the selected OOD images, and each participant's posterior-minus-anterior measurement. Pixel descriptors use displayed luminance resized to 128×128. References to five participants in this file denote responses, not five independent samples of each image. Full outputs include [voxel draws](results/voxel_draws.csv), [covariate overlap](results/covariates.csv), [design diagnostics](results/design.csv), [subtype support](results/subtypes.csv) and [repeat exceptions](results/repeat_exceptions.csv). No example images were selected.

Run from the project root in the braindive environment with the documented local inputs and a new output directory. The command uses CPU only.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.opa_robustness references/opa_robustness/new_results
```

Codex assisted with reading the paper and code, implementing and testing the sensitivity analyses, producing figures and drafting the report. Author validation and the team's disclosure of earlier Cursor/Codex contributions should be completed before submission.
