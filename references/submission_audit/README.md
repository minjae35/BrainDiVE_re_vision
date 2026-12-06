# BrainDiVE replication fidelity on LAION-fMRI

We tested BrainDiVE in a new cohort and dataset using CoCa category accuracy, transfer to held-out encoders, and measured fMRI contrasts on viewed stimuli. Observer choices from original Tables 2 and 4 remain unmeasured. Food and Mean5 require an independent food localizer, which was unavailable in LAION-fMRI. [Paper and supplement](https://arxiv.org/pdf/2306.03089) · [Replication design](../replication-protocol.md) · [Human-rating proposal](review-response.md)

## Comparison with the original study

### Encoder

We trained linear voxel readouts on normalized 512-dimensional features from frozen LAION-2B ViT-B/16. The loss was MSE, with AdamW, an exponential learning-rate schedule, and 100 epochs. Each LAION-fMRI participant contributed 4,712 unique training images and 641 shared test images. NSD used roughly 9,000 and 1,000, respectively.

Normalization used training trials. We report Pearson r² and 1 − SSE/SST on fixed predictions separately. Their equivalence is unresolved by original Fig. S.19. The full spatial-gradient movies remain outside the replicated outputs.

### Generation and masks

We generated 512 px images with SD 2.1-base, 50 DPM-Solver++ steps, SAG 0.75, and an empty prompt. The guidance gradient comes from the mean target prediction. The pilot used γ = 100 and the paper used γ = 130. Byte-level equivalence of the community weights and calibration of the effective gradients remain unverified.

The LAION-fMRI targets intersect fLoc z > 2 with the encoder axis. NSD typically used t > 2 and specified t > 5 for FFA/OFA visualization and evaluation. A food-selective ROI needs a functional contrast beyond image classifier labels or generic ventral atlas parcels. [Official implementation](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37) · [Generation code](../../laion_pipeline/guidance.py)

## Table 1 pilot and 100-seed follow-up

We ranked natural images by measured beta and generated images by the guiding encoder's prediction. Across 20 participant–category cells, CoCa ViT-L/14 assigned the category of the highest-cosine prompt among the original 37. The generated top 10% kept 3/25 images for face and scene and 10/100 for body and text. The natural top 1% kept 54/5,353 images.

Effects are percentage points (generated minus natural), averaged over 5 participants. Comparisons to the original cohort are unpaired.

| Category | All natural | Natural top 2% | Natural top 1% | Generated top 20% | Generated top 10% | 10%−1% | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Face | 21.5 | 54.1 | 56.3 | 84.0 | 80.0 | +23.7 | .375 |
| Scene | 19.3 | 58.0 | 58.9 | 100.0 | 100.0 | +41.1 | .250 |
| Body | 33.3 | 56.9 | 59.3 | 57.0 | 54.0 | −5.3 | 1.000 |
| Text | 20.9 | 53.9 | 62.2 | 52.0 | 52.0 | −10.2 | 1.000 |

Face and scene followed the original direction. For body and text, the ranked generated sets had lower mean accuracy than the ranked natural sets. All four Holm-adjusted p-values exceeded .05. One selected face or scene image changes individual accuracy by 33.3 points. The later paper-scale comparison uses a different candidate pool. [Participant scores and denominators](results/table1.csv) · [Paper-scale comparison](../generation_audit/paper_scale/results.md)

## FFA/OFA transfer and OPA image content

Target gains were positive in 20/20 guide–evaluator pairs for FFA and OFA. Relative selectivity was positive in 20/20 pairs for OFA and 11/20 for FFA. These 20 guide–evaluator pairs are not independent; they reuse the same five participants.

Across all seeds, CoCa contrasts for realistic faces and abstract face shapes followed the original direction in 5/5 participants for each attribute. That fell to 2/5 for each on the top five. Original Table 2 used observer responses and asked about animals and abstract shapes or lines more broadly. NeuroGen remains unevaluated.

For OPA, we recovered the normalized-weight partitions. Angularity changed sign between generated and retrieved images (Holm p = 0.25 for all four generated attributes). Shared anatomy, correspondence with the original clusters, and observer-rated semantic differences remain unverified.

## Measured fMRI

The prespecified secondary analysis used 1,492 shared images. For each comparison, we kept images with exactly one cue and required whole-word matches in at least 2 of 5 human captions and at least 5 images per group. Betas come from official held-out caches. The 4,712 unique images used to define the OPA clusters were disjoint from the shared stimuli. NSD in the table denotes source images viewed by the same LAION-fMRI participants.

- H1 compares face minus scene responses on face-cued and place-cued images.
- H2 compares FFA minus OFA responses on face-cued and abstract-shape-cued images.
- H3 compares posterior minus anterior OPA responses on indoor-cued and outdoor-nature-cued images.

The cells give image counts, group interaction [95% pointwise CI], and Holm p. [Analysis plan](analysis-plan.md)

| Stimulus source | H1 Face versus scene | H2 FFA–OFA | H3 OPA |
|---|---|---|---|
| **OOD 371 images, primary analysis** | 1/22, estimate unavailable | 1/60, estimate unavailable | 11/12, **+0.275 [0.189, 0.361], .1875** |
| LAION 641 images | 12/62, +0.953 [0.847, 1.060], .5625 | 12/10, −0.032 [−0.239, 0.174], 1.000 | 22/14, +0.072 [0.054, 0.090], .5625 |
| NSD 240 images | 6/48, +0.800 [0.695, 0.904], .5625 | 6/0, estimate unavailable | 23/8, +0.245 [0.114, 0.375], .5625 |
| THINGSplus 240 images | 0/8, estimate unavailable | 0/2, estimate unavailable | 7/2, estimate unavailable |

OOD H3 was positive in all participants. Mean indoor-minus-nature effects were +0.103 in posterior OPA and −0.171 in anterior OPA, with both negative in Sub-01. H2 was estimable only in LAION, where 3/5 participants agreed in direction.

The primary OOD family has 3 slots and the reference family has 9. Unavailable cells enter Holm adjustment as p = 1 only. The exact test uses 32 sign assignments, with a minimum two-sided p of .0625. The unadjusted t intervals use a different reference distribution. [Participants and simple effects](results/participants.csv) · [Contrasts and exclusions](results/contrasts.csv)

### Stimulus and model overlap

Realism, distance, naturalness, and other visual properties can vary together across caption groups. LAION-natural and the encoder and CoCa weights draw from the LAION-2B family. Disjoint fMRI split IDs leave pretraining exposure unresolved. H3 uses human captions and measured betas within clusters defined by the model.

## Replay

The analysis plan was fixed at `03bd387` after prior project results were known. Use the official `download_captions` release in a Git-ignored cache and supply a new output directory. The shared outputs omit original captions, author IDs, and images.

```bash
/venv/braindive/bin/python -m laion_pipeline.semantic_audit cache/submission_audit/stimuli/task-images_desc-captions.csv references/submission_audit/new_results
```

[Priorities for follow-up validation](priorities.md) · [Participant-level split performance and limitations](../generalization/roi/README.md)

[NeurIPS publication](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ef0c0a23a1a8219c4fc381614664df3e-Abstract-Conference.html) · [Official implementation notes](https://github.com/aluo-x/BrainDiVE/blob/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37/README.md) · [Original study on the Food ROI](https://doi.org/10.1038/s42003-023-04546-2) · [Caption release documentation](https://laion-fmri.hebartlab.com/stimulus_derivatives.html) · [Stimulus sources](https://laion-fmri.hebartlab.com/stimulus_data.html) · [Dataset FAQ](https://laion-fmri.hebartlab.com/faq.html) · [Encoder model card](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K) · [CoCa model card](https://huggingface.co/laion/CoCa-ViT-L-14-laion2B-s13B-b90k)

[Full Figure/Table crosswalk, source-pool scores, and checks](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/submission_audit/README.md)
