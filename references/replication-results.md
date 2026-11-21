# BrainDiVE replication pilot on LAION-fMRI

In the five-participant LAION-fMRI pilot, the face and scene results followed the direction of the original study. All four primary category contrasts had Holm-adjusted p > 0.05. The two-cluster OPA comparison agreed with parts of the original image-content pattern. [100-seed body/text follow-up](submission_audit/README.md) · [Paper-scale Table 1](generation_audit/paper_scale/results.md)

## Data and target masks

We fit linear voxel weights and biases with MSE on unit-normalized 512-dimensional features from a frozen LAION-2B ViT-B/16 backbone and used the epoch-100 readouts. LAION-fMRI supplied 4,712 participant-unique training images and 641 shared test images. The corresponding counts in NSD were approximately 9,000 and 1,000.

We intersected native category parcels with fLoc z > 2 and the encoder mask. NSD generally used t > 2, with t > 5 specified in the paper for FFA/OFA visualization and evaluation. The public demo loads t2 masks. Food was a possible classifier label. The four guidance targets excluded it because an independent food localizer was unavailable. [Frozen protocol](replication-protocol.md) · [Original paper](https://arxiv.org/pdf/2306.03089) · [Official code](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37)

## Generation and ranking

The pilot used seeds 0–24 and matched unconditional baselines. SD 2.1-base generated 512 px images with 50 DPM-Solver++ steps, SAG 0.75, an empty prompt, and γ = 100. The paper used γ = 130, and byte-level equivalence of the community checkpoint was unverified.

We ranked generated images by the guiding encoder's predicted response and natural images by measured, session-normalized betas averaged across repeats. The natural pool contained all 5,353 training and shared images per participant. For both pools, CoCa ViT-L/14 LAION-2B assigned the category of the highest-cosine prompt among 37. Rounding up gave 3 and 5 generated images for 10% and 20%, and 54 and 108 natural images for 1% and 2%.

## Category selectivity

Classification accuracy was higher for the full guided set than for the matched baseline in every participant and category. For the primary comparison (generated top 10% minus natural top 1%), the differences were +23.7 points for face, +41.1 for scene, +0.7 for body, and −15.6 for text. A single generated image changes one participant's top-decile accuracy by 33.3 points.

| Target | Baseline | All generated | All natural | Generated top 10% | Natural top 1% | Generated top 20% | Natural top 2% | Primary contrast Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Face | 28.0 | 73.6 | 21.5 | 80.0 | 56.3 | 84.0 | 54.1 | 0.375 |
| Scene | 48.0 | 96.0 | 19.3 | 100.0 | 58.9 | 100.0 | 58.0 | 0.250 |
| Body | 12.0 | 51.2 | 33.3 | 60.0 | 59.3 | 64.0 | 56.9 | 1.000 |
| Text | 8.0 | 39.2 | 20.9 | 46.7 | 62.2 | 52.0 | 53.9 | 1.000 |

We weighted participants equally and used two-sided exact paired sign flips with Holm correction across the four categories. Predicted responses increased in target and off-target ROIs. Face guidance raised the body response by +0.517, and body guidance raised the face response by +0.606.

## FFA and OFA

Sub-01 guided 25 images each for integrated FFA (293 voxels) and OFA (129 voxels), with matched baselines. Independent encoders estimated target-response gains of +0.789 and +0.659, respectively, with positive gains in 4/4 evaluators for each. Relative selectivity was positive in 3/4 for FFA and 4/4 for OFA. For both target gains, the two-sided exact p was 0.125 (Holm p = 0.50 across four contrasts).

The fine-grained CLIP comparisons were nonsignificant after Holm correction. Broad CoCa face counts were 11/25 for FFA and 16/25 for OFA. These are encoder and classifier scores. Original Table 2 used observer choices. [Five-generator transfer analysis](submission_audit/README.md)

## OPA cluster images

Two clusters defined from the readout weights covered the original OPA exactly in each participant. Refits agreed on 100% of voxels after 32 restarts and allowing label swaps. Centroid y set the labels, with within-hemisphere y-ordering probabilities of 0.494–0.940. On the 641 shared natural stimuli, predicted and measured cluster differences had participant correlations of r = 0.622–0.766.

The table gives posterior minus anterior CoCa scores across all generated seeds and for the top 54 natural images by measured response in each cluster.

| Attribute | Generated difference | Natural difference | Participants with positive generated differences | Generated raw p | Generated Holm p |
|---|---:|---:|---:|---:|---:|
| Angular/geometric | +0.0033 | −0.0042 | 4/5 | 0.2500 | 0.250 |
| Indoor | +0.0092 | +0.0170 | 4/5 | 0.1250 | 0.250 |
| Natural | −0.0074 | −0.0032 | 0/5 | 0.0625 | 0.250 |
| Far away | −0.0192 | −0.0224 | 0/5 | 0.0625 | 0.250 |

The indoor, natural, and distant contrasts partly agreed with the original paper. The sign of the angularity contrast flipped between generation and retrieval. All generated-attribute Holm p-values were 0.250. These scores describe image content. Homology to NSD clusters and human preference remain open questions. [Measured OPA analysis on natural and OOD stimuli](opa_robustness/README.md)

## Records

The audit verified 750 new 512×512 RGB PNGs, matching initial latents, 37,500 step records, and finite, nonzero gradient corrections. Natural retrieval covered 24,201 unique image IDs across 26,765 participant-image rows. Per-ROI means agreed with independent 64-bit calculations within 0.000002. The pilot used existing fMRI and automated image scores.

Look under `runs/replication/` for the local outputs.

- Inputs and image-level values: `targets.json`, `natural.csv`, `generated.csv`, `shared_test.csv`
- Group and participant results: `report/category.csv`, `opa_attributes.csv`, `predicted_gains.csv`, `subject_statistics.json`
- Native voxel maps and ranked panels: `report/voxel_maps.pdf`, `report/*_categories.jpg`, `*_OPA.jpg`, `sub-01_FFA_OFA.jpg`

[Vast billing components](https://github.com/vast-ai/docs/blob/main/guides/reference/billing.mdx)

[Full Figure/Table crosswalk, participant details, and pilot-era expansion estimates](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/replication-results.md)
