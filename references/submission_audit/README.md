# BrainDiVE replication fidelity on LAION-fMRI

The replication tests BrainDiVE on an independent cohort and dataset. Its endpoints are CoCa category accuracy for generated images, transfer to held-out encoders, and fMRI contrasts for viewed stimuli. The observer choices in original Tables 2 and 4 remain unmeasured. Food and Mean5 were not evaluated because LAION-fMRI lacks a validated independent food localizer. [Paper and supplement](https://arxiv.org/pdf/2306.03089) · [Replication design](../replication-protocol.md) · [Human-rating proposal](review-response.md)

## Comparison with the original study

The encoder uses frozen LAION-2B ViT-B/16, normalized 512-dimensional features, linear voxel readouts, MSE, AdamW, an exponential learning-rate schedule, and 100 epochs. The LAION-fMRI replication uses 4,712 unique training and 641 shared test images per participant, versus roughly 9,000/1,000 for NSD. It estimates normalization from training trials and reports Pearson r² separately from 1−SSE/SST for fixed predictions. Original Figure S.19 does not resolve equivalence of those metrics, and the full spatial-gradient movies were not reproduced.

The generation setup follows SD 2.1-base, 512 px, 50-step DPM-Solver++, SAG 0.75, an empty prompt, and the gradient of the mean target prediction. The pilot used γ=100 versus the paper's γ=130. The community weights were not byte-verified against the original, effective gradients were not calibrated, and NSD t thresholds (typically t>2, t>5 for FFA/OFA visualization and evaluation) differ from the fLoc z>2 and encoder-axis intersection here. Food classifier labels or generic ventral atlas parcels do not validate a food-selective ROI. [Official implementation](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37) · [Generation code](../../laion_pipeline/guidance.py)

## Table 1 pilot and 100-seed follow-up

Natural images were ranked by measured beta, generated images by guiding-encoder prediction. We reranked 20 participant–category cells using CoCa ViT-L/14 and the highest cosine among the original 37 prompts. The top 10% retained 3/25 images for face and scene and 10/100 for body and text. The natural top 1% retained 54/5,353. The effects below are percentage points (generated minus natural), averaged over 5 participants. Original participants are unpaired with this cohort.

| Category | All natural | Natural top 2% | Natural top 1% | Generated top 20% | Generated top 10% | 10%−1% | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Face | 21.5 | 54.1 | 56.3 | 84.0 | 80.0 | +23.7 | .375 |
| Scene | 19.3 | 58.0 | 58.9 | 100.0 | 100.0 | +41.1 | .250 |
| Body | 33.3 | 56.9 | 59.3 | 57.0 | 54.0 | −5.3 | 1.000 |
| Text | 20.9 | 53.9 | 62.2 | 52.0 | 52.0 | −10.2 | 1.000 |

Face and scene reproduced the original direction. Body and text did not show a positive mean generation advantage in this comparison. None was Holm-significant. One selected face or scene image changes individual accuracy by 33.3 points. The [participant scores and denominators](results/table1.csv) and the [later paper-scale comparison](../generation_audit/paper_scale/results.md) describe separate candidate pools.

For FFA/OFA, all 20/20 independent encoder pairs showed target gains for each direction. Relative selectivity was positive for OFA in 20/20 and FFA in 11/20. Across all seeds, the CoCa contrasts for realistic faces and abstract face shapes agreed with the original claim in 5/5 participants for each attribute, falling to 2/5 each on the top five. The 20 model pairs reuse the same five people. Original Table 2 asks about animals and abstract shapes or lines more broadly and reports human responses. NeuroGen was not evaluated. For OPA, normalized-weight partitions were recoverable, while shared anatomy, original cluster identities, and full observer-rated semantic differences remain unverified. Angularity reversed direction between generated and naturally retrieved images (Holm p=0.25 for all four generated attributes).

## Measured fMRI

The prespecified secondary analysis uses 1,492 shared images and selects groups with whole-word cues in at least 2 of 5 human captions. Images qualifying for both or neither group are excluded. Each side requires at least 5 images. Betas come from official held-out caches, and the 4,712 unique images used to define the OPA clusters exclude the shared stimuli. NSD denotes source images viewed by the same LAION-fMRI participants.

H1 contrasts face−scene across face and place cues. H2 contrasts FFA−OFA across face and abstract-shape cues. H3 contrasts posterior−anterior OPA across indoor and outdoor-nature cues. Values below are image counts, group interaction [95% pointwise CI], and Holm p in that order. [Analysis plan](analysis-plan.md)

| Stimulus source | H1 Face versus scene | H2 FFA–OFA | H3 OPA |
|---|---|---|---|
| **OOD 371 images, primary analysis** | 1/22, estimate unavailable | 1/60, estimate unavailable | 11/12, **+0.275 [0.189, 0.361], .1875** |
| LAION 641 images | 12/62, +0.953 [0.847, 1.060], .5625 | 12/10, −0.032 [−0.239, 0.174], 1.000 | 22/14, +0.072 [0.054, 0.090], .5625 |
| NSD 240 images | 6/48, +0.800 [0.695, 0.904], .5625 | 6/0, estimate unavailable | 23/8, +0.245 [0.114, 0.375], .5625 |
| THINGSplus 240 images | 0/8, estimate unavailable | 0/2, estimate unavailable | 7/2, estimate unavailable |

OOD H3 was positive in all participants. Mean indoor-minus-nature simple effects were +0.103 posterior and −0.171 anterior, with both negative in Sub-01. H2 was estimable only in LAION, with 3/5 agreeing in direction. The primary OOD family has 3 slots and the reference family has 9. Unavailable cells enter Holm adjustment only as p=1. With 32 exact sign assignments, the minimum two-sided p is .0625. The unadjusted t intervals do not imply significance under that test. Caption groups do not isolate realism, distance, naturalness, or other correlated visual properties. [Participants and simple effects](results/participants.csv) · [Contrasts and exclusions](results/contrasts.csv)

LAION-natural and the encoder/CoCa weights draw from the LAION-2B family. Disjoint fMRI split IDs cannot rule out pretraining overlap, and exact exposure is unknown. The human-caption labels and measured betas do not use model predictions. H3 still depends on model-defined cluster membership.

## Replay

The analysis plan was fixed at `03bd387` after prior project results were known. Use the official `download_captions` release in a Git-ignored cache and supply a new output directory. The shared outputs omit original captions, author IDs, and images.

```bash
/venv/braindive/bin/python -m laion_pipeline.semantic_audit cache/submission_audit/stimuli/task-images_desc-captions.csv references/submission_audit/new_results
```

[Priorities for follow-up validation](priorities.md) · [Participant-level split performance and limitations](../generalization/roi/README.md)

[NeurIPS publication](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ef0c0a23a1a8219c4fc381614664df3e-Abstract-Conference.html) · [Official implementation notes](https://github.com/aluo-x/BrainDiVE/blob/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37/README.md) · [Original study on the Food ROI](https://doi.org/10.1038/s42003-023-04546-2) · [Caption release documentation](https://laion-fmri.hebartlab.com/stimulus_derivatives.html) · [Stimulus sources](https://laion-fmri.hebartlab.com/stimulus_data.html) · [Dataset FAQ](https://laion-fmri.hebartlab.com/faq.html) · [Encoder model card](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K) · [CoCa model card](https://huggingface.co/laion/CoCa-ViT-L-14-laion2B-s13B-b90k)

[Full Figure/Table crosswalk, source-pool scores, and checks](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/submission_audit/README.md)
