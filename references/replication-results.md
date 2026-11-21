# BrainDiVE replication pilot on LAION-fMRI

This pilot used five LAION-fMRI participants, four broad category targets, and two OPA clusters. It recovered the direction of the face and scene category effects and parts of the OPA image-content pattern. The primary category contrasts were nonsignificant. The later 100-seed body/text follow-up and paper-scale Table 1 experiment have separate results. [100-seed follow-up](submission_audit/README.md) · [Paper-scale Table 1](generation_audit/paper_scale/results.md)

## Setup

Each epoch-100 readout used a frozen LAION-2B ViT-B/16 backbone, unit-normalized 512-dimensional features, linear voxel weights and bias, and MSE. LAION-fMRI used 4,712 participant-unique training images and 641 shared test images. The original NSD analysis used approximately 9,000 and 1,000, respectively. We intersected native category parcels, fLoc z>2, and the encoder mask. NSD usually used t>2 and the paper specifies t>5 for FFA/OFA visualization and evaluation. The public demo loads t2 masks. Food was not evaluated because an independent localizer was unavailable. Food remained a possible classifier output. [Frozen protocol](replication-protocol.md) · [Original paper](https://arxiv.org/pdf/2306.03089) · [Official code](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37)

The pilot used seed 0–24 with matched unconditional baselines, SD 2.1-base, 512 px, DPM-Solver++ with 50 steps, SAG 0.75, an empty prompt, and γ=100 (paper γ=130). The community checkpoint's byte-level equivalence was unverified. Generated images were ranked by guiding-encoder response. Natural images were ranked by measured, session-normalized betas averaged over repetitions, from all 5,353 training and shared images per participant. The same CoCa ViT-L/14 LAION-2B probe assigned the category of the highest-cosine prompt among 37. Fractions rounded up to 3/5 generated images (10%/20%) and 54/108 natural images (1%/2%).

## Findings

**Category selectivity.** Generated-set accuracy exceeded matched-baseline accuracy in all participants and categories. Differences between the generated top 10% and natural top 1% were +23.7, +41.1, +0.7, and −15.6 percentage points for face, scene, body, and text. One generated image changes a participant's top-decile accuracy by 33.3 points. Inference uses equally weighted participants, two-sided exact paired sign flips, and Holm correction across four categories. All four adjusted p-values exceeded 0.05. Guiding-encoder increases occurred in target and off-target ROIs, including face-guided increases in body (+0.517) and body-guided increases in face (+0.606).

| Target | Baseline | All generated | All natural | Generated top 10% | Natural top 1% | Generated top 20% | Natural top 2% | Primary contrast Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Face | 28.0 | 73.6 | 21.5 | 80.0 | 56.3 | 84.0 | 54.1 | 0.375 |
| Scene | 48.0 | 96.0 | 19.3 | 100.0 | 58.9 | 100.0 | 58.0 | 0.250 |
| Body | 12.0 | 51.2 | 33.3 | 60.0 | 59.3 | 64.0 | 56.9 | 1.000 |
| Text | 8.0 | 39.2 | 20.9 | 46.7 | 62.2 | 52.0 | 53.9 | 1.000 |

**FFA and OFA.** This pilot used 25 Sub-01 images each for integrated FFA (293 voxels), OFA (129), and matched baselines. Independent encoders showed target-response gains of +0.789 and +0.659, positive in 4/4 cases for each. Relative selectivity was positive in 3/4 for FFA and 4/4 for OFA. Two-sided exact p for target gain was 0.125 for both (Holm p=0.50 across four contrasts). The fine-grained CLIP comparisons were nonsignificant after Holm correction. Broad CoCa face hits were 11/25 for FFA and 16/25 for OFA. These endpoints do not reproduce the observer choices in original Table 2. The later five-generator transfer analysis is summarized in the [submission audit](submission_audit/README.md).

**OPA.** Two weight-defined clusters exactly covered the original OPA in each participant. Refit agreement was 100% after 32 restarts and allowing label swaps. Centroid y determined the labels, while within-hemisphere y-ordering probabilities ranged from 0.494–0.940. Predicted and measured cluster differences on the 641 shared natural stimuli correlated at r=0.622–0.766 across participants. Generated-image CoCa differences are posterior minus anterior over all seeds, with comparable natural retrieval using the top 54 measured responses per cluster.

| Attribute | Generated difference | Natural difference | Participants with positive generated differences | Generated raw p | Generated Holm p |
|---|---:|---:|---:|---:|---:|
| Angular/geometric | +0.0033 | −0.0042 | 4/5 | 0.2500 | 0.250 |
| Indoor | +0.0092 | +0.0170 | 4/5 | 0.1250 | 0.250 |
| Natural | −0.0074 | −0.0032 | 0/5 | 0.0625 | 0.250 |
| Far away | −0.0192 | −0.0224 | 0/5 | 0.0625 | 0.250 |

The indoor, natural, and distant directions partly agree with the original paper. Angularity reversed between generation and retrieval. None of the generated-attribute tests was significant after Holm correction. Neither homology to the NSD clusters nor human preference was established. The [measured OPA analysis](opa_robustness/README.md) addresses a separate endpoint on existing natural and OOD stimuli.

## Records

The audit verified 750 new 512×512 RGB PNGs, matching initial latents, 37,500 step records, and finite nonzero gradient corrections. Natural retrieval contains 24,201 unique image IDs across 26,765 participant-image rows. Per-ROI means agreed with independent 64-bit calculations within 0.000002. The study collected no new human ratings or fMRI on generated stimuli.

Local outputs under `runs/replication/` include `targets.json`, `natural.csv`, `generated.csv`, and `shared_test.csv`. Group and participant outputs include `report/category.csv`, `opa_attributes.csv`, `predicted_gains.csv`, and `subject_statistics.json`. The native maps and ranked panels are `report/voxel_maps.pdf`, `report/*_categories.jpg`, `*_OPA.jpg`, and `sub-01_FFA_OFA.jpg`.

[Vast billing components](https://github.com/vast-ai/docs/blob/main/guides/reference/billing.mdx)

[Full Figure/Table crosswalk, participant details, and pilot-era expansion estimates](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/replication-results.md)
