# BrainDiVE replication pilot on LAION-fMRI

## Study design in relation to the original paper

Luo et al. trained a higher-visual encoder on approximately 9,000 participant-specific images per NSD participant and evaluated it on approximately 1,000 shared images. The main text focused on S1, S2, S5, and S7. Table 1 used S1 and S2, and the supplement included 8 participants in the category analysis. For each of the 5 independent LAION-fMRI participants, the pilot used an existing epoch-100 readout trained on 4,712 unique images and measured responses to 641 shared LAION images. The later paper-scale Table 1 comparison is reported separately. [Paper and supplementary material](https://arxiv.org/pdf/2306.03089) · [Official code](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37) · [Paper-scale results](generation_audit/paper_scale/results.md)

- **Encoder and generation.** The original method used unit-normalized 512-dimensional embeddings from a frozen LAION-2B ViT-B/16, voxel-wise linear weights and biases, MSE, and 100 epochs. The port used the 5 existing models as saved. The usual NSD threshold was t > 2, and §4.3 specifies t > 5 for FFA/OFA visualization and evaluation. The official demo loads the t2 files. For LAION-fMRI, we intersected each native-space category parcel with its corresponding fLoc z > 2 mask and the encoder mask. The original generation settings were 512 px, SD 2.1-base, DPM-Solver++ with 50 steps, SAG 0.75, an empty prompt, and γ=130. This run used γ=100, consistent with the preceding experiments and the public demo recommendation. We used the same community distribution of SD 2.1-base as in the preceding experiments. Byte-level identity with the original weights was unverified.
- **Stimulus retrieval and classification.** Natural images were ranked by **measured betas** within the same ROI, using session-normalized values averaged across repetitions. The descriptive retrieval used each participant's full replication pool of 5,353 training and shared images. Generated images were ranked by **predicted responses**, obtained by running the saved PNGs through the guiding encoder. Both sources were evaluated using the same CoCa ViT-L/14 LAION-2B model and the 37 prompts from Supplementary §15. We compared the category of the prompt with the highest cosine similarity with the target category. Food was a possible misclassification. The earlier OpenAI CLIP results based on category-wise sums of softmax scores measure a different quantity.
- **Samples and denominators.** Each participant used the same seeds 0–24 for the four categories (face/scene/body/text) and the two OPA clusters. The original paper generated 1,000 images per broad category and 500 per OPA cluster or individual ROI. Applying the Table 1 fractions gave 3 and 5 images for the generated top 10% and 20% after rounding up, and 54 and 108 images for the natural top 1% and 2%. One image changes a participant's generated top 10% accuracy by 33.3 percentage points. The unconditional generation baseline for a given seed is shared across participants and conditions.
- **Statistical units.** Scores or paired differences were first computed within each participant, then averaged with equal weight across the 5 participants. The primary contrast is the difference in category accuracy between the generated top 10% and natural top 1%. We used a two-sided exact sign-flip test under sign exchangeability of participant effects, with Holm correction across the four categories. The four OPA attributes form a separate correction family. Inference is conditional on the matched seeds and shared images. The minimum two-sided p-value is 0.0625 with 5 participants and 0.125 with 4 independent evaluators. CLIP image classification, encoder predictions, measured betas for natural images, and human perceptual judgments are distinct outcomes.
- **Scope of the official materials.** The public checkout contains a category guidance example and the encoder and diffusion code. That commit does not contain the separate sub-ROI generation script listed in its README, the exact vMF initialization and concentration settings, or a script that runs the Table 1 evaluation. We implemented the winning-prompt rule from the supplement and fixed the OPA settings and voxel columns before generation. [Frozen protocol](replication-protocol.md)

## Correspondence to the original figures and tables

| Original item | Original question and materials | LAION-fMRI counterpart and remaining differences |
|---|---|---|
| Fig. 1 | Generation examples for multiple targets | Ranked panels by participant for 4 broad categories and two OPA clusters. Food was excluded. |
| Fig. 2 | Diffusion using encoder gradients on the predicted clean image | Reused the official denoising loop and recorded gradient diagnostics for 50 steps and initial noise hashes. |
| Fig. 3 | Locations of category-selective voxels in S1 | Native T1w projections for 5 participants of the 4 category masks represented in the encoder. The original uses the NSD surface and includes a Food mask. |
| Fig. 4, S.1–S.8 | Natural images ranked by measured response and generated images ranked by predicted response for each target | Natural and generated top-5 panels for 4 categories per participant. Earlier FFA1/PPA/EBA experiments provide individual-parcel references. |
| Table 1, S.1–S.4 | 5-way winning-prompt accuracy for highly ranked natural and generated subsets | Used the 5-way decision and ranking rules. The evaluation covers 4 target categories and 5 participants. The small selected subsets and absence of Food limit direct comparison with the original Mean5. |
| Fig. 5, S.20–S.23 | Top natural and generated images for FFA and OFA, with a NeuroGen comparison in the main text | Reused the combined FFA/OFA stimuli for Sub-01 and scores from 4 other encoders. Provided natural and generated top-5 panels. NeuroGen outputs and independent generations for all 5 participants were unavailable at this stage. |
| Table 2, S.5 | Human FFA/OFA/Same responses and standard errors for photorealistic faces, animals, and abstract shapes/lines | No new behavioral data for the three questions. Responses from independent encoders and earlier CLIP attribute scores provide supplementary evidence. |
| Fig. 6, S.24 | Surface distribution of vMF weight clusters within OPA and Food | 2 OPA vMF clusters, with coordinates, sizes, native-space projections, and checks against measured test responses in 5 participants. Food was excluded. |
| Fig. 7, S.27–S.28 / Table 3, S.6 | Natural and generated examples for two Food clusters and human judgments of healthiness, vegetables/fruits, color, and distance | Not evaluated because no independently defined Food ROI was available. Food classifier outputs were not used to define a mask. |
| Fig. 8, S.25–S.26 | Natural and generated top-10 images for each OPA cluster and indoor/outdoor differences | Natural and generated top-10 panels for each cluster in 5 participants and attribute differences between clusters with anatomically ordered labels. A one-to-one correspondence with the paper's cluster numbers remains unverified. |
| Table 4, S.7 | Human group judgments and standard errors for angular/geometric, indoor, natural, and far away | Computed fixed CoCa prompt contrasts for the same 4 concepts. Human choice proportions and their standard errors were not measured. |
| S.9–S.18 | Spatial gradients and intermediate RGB trajectories for 2 examples per category in S1 | Step-wise loss, response, and gradient correction norm traces are available for 4 categories. The supplementary spatial heatmaps and intermediate RGB outputs, as well as the Food trajectory, are unavailable. |
| S.19 | Voxel-wise encoder R² maps on shared test images | Mapped existing voxel-wise Pearson r² for the 641 test images to native coordinates for 5 participants. Evaluation covered only LAION-fMRI higher-visual voxels. |

The original paper used food-selective voxels from an external study alongside the face, scene, body, and text localizers. No equivalent food localizer was identified in LAION-fMRI. Food-targeted generation, subdivision of the Food ROI, and the mean across 5 generation categories were therefore not evaluated. The study collected no new human ratings or fMRI responses to generated stimuli.

## Independent checks of the OPA subdivision

We checked the frozen target manifest against independently calculated fLoc contrasts and the rsquare NIfTI affine. In all five participants, the two OPA clusters were disjoint and together exactly covered the original OPA voxel set. Coordinates recomputed directly from the NIfTI voxel indices also matched. After randomizing row order and refitting from 32 initializations, assignment agreement was 100% for all participants when label swaps were allowed. Cluster assignment did not use images, coordinates, or biases.

| Participant | Posterior / anterior voxels | Cosine similarity between weight centroids | Anterior−posterior centroid y difference (mm) | Pearson r between predicted and measured cluster differences for shared natural images |
|---|---:|---:|---:|---:|
| Sub-01 | 448 / 481 | 0.661 | 7.65 | 0.652 |
| Sub-03 | 384 / 500 | 0.655 | 3.05 | 0.712 |
| Sub-05 | 163 / 312 | 0.709 | 6.49 | 0.622 |
| Sub-06 | 233 / 383 | 0.713 | 1.82 | 0.669 |
| Sub-07 | 563 / 311 | 0.594 | 1.78 | 0.766 |

For each of the 641 replication test images, we computed the difference between the two OPA clusters. The final column correlates predicted and measured differences across images. The posterior and anterior labels follow centroid y, so a positive centroid gap does not independently validate the subdivision. Within hemispheres, the probability that an anterior voxel had a larger y coordinate than a posterior voxel (ties weighted 0.5) ranged from 0.494–0.940. Separation by rank was nearly absent in Sub-07's left hemisphere. Variable spatial overlap limits evidence for a shared, sharp anatomical boundary.

## FFA and OFA

We used the existing sets of 25 images each for combined FFA (FFA1 ∪ FFA2, 293 voxels), OFA (129 voxels), and the seed-matched baseline from Sub-01. Across the four independent participant encoders, mean predicted target responses increased over baseline by +0.789 for FFA and +0.659 for OFA, with positive changes in 4/4 participants for each ROI. Within the same face network, standardized relative selectivity was positive in 3/4 for FFA and 4/4 for OFA. All 5/5 encoders showed increased target responses when pooled, including the Sub-01 encoder used for generation.

In the earlier fine-grained CLIP probe, the mean FFA−OFA differences were +0.089 for realistic whole face, −0.085 for nonhuman face, and −0.077 for abstract face shape. The directions partly agree with the original paper, but none of the 6 attributes showed a significant difference after Holm correction. This result comes from one generator participant with 25 seeds. Replication of the three human judgments in the original Table 2 and the NeuroGen comparison remains unverified. The five items in the evaluation plan of the earlier results JSON arose from an incorrect parsing of the Table 2 headers. The correspondence table above lists the three original items.

In this 5-way CoCa evaluation, 11/25 existing FFA images and 16/25 OFA images were classified as face. The original paper asked which group contained more realistic faces. This evaluation identifies the winning prompt. The increase in predicted target response was reproduced, while FFA showed no advantage in broad face-category accuracy for these stimuli. The two-sided exact p-value for target-response increases was 0.125 for each ROI across the 4 independent evaluators. Holm p was 0.50 for all four comparisons, including relative selectivity within the face network.

## Category selectivity results

The table gives equally weighted participant-level hit rates (%). The seed-matched baseline comprises 25 distinct images. Food was the winning class for one baseline image.

| Target | Baseline | All generated | All natural | Generated top 10% | Natural top 1% | Generated top 20% | Natural top 2% | Primary contrast Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Face | 28.0 | 73.6 | 21.5 | 80.0 | 56.3 | 84.0 | 54.1 | 0.375 |
| Scene | 48.0 | 96.0 | 19.3 | 100.0 | 58.9 | 100.0 | 58.0 | 0.250 |
| Body | 12.0 | 51.2 | 33.3 | 60.0 | 59.3 | 64.0 | 56.9 | 1.000 |
| Text | 8.0 | 39.2 | 20.9 | 46.7 | 62.2 | 52.0 | 53.9 | 1.000 |

Across all participants and four categories, accuracy over all generated images exceeded the matched baseline. Mean primary contrasts were +23.7 for face, +41.1 for scene, +0.7 for body, and −15.6 percentage points for text. Face and scene matched the original direction, body showed little difference, and text went in the opposite direction. For the five participants, top-three hits were 3, 2, 2, 3, and 2 for face, 3 for each participant for scene, 2, 1, 1, 3, and 2 for body, and 0, 2, 0, 3, and 2 for text. All four contrasts had p > 0.05 after Holm correction. The pilot did not establish a generation advantage across all categories.

Mean guiding-encoder predictions after subtracting the seed-matched baseline were +0.804 for face, +0.421 for scene, +0.814 for body, and +0.521 for text. Face guidance also increased the predicted body response by +0.517, and body guidance increased the predicted face response by +0.606. Interpreting category selectivity therefore requires considering the pattern of target-response increases, contrasts with other ROIs, and image categories assigned by CoCa.

## OPA attribute results

Each value is the mean across 5 participants of the **posterior−anterior** CoCa prompt contrast (difference in cosine similarities). All seeds were used for generated images. The natural set comprised the 54 images with the highest measured betas for each cluster.

| Attribute | Generated difference | Natural difference | Participants with positive generated differences | Generated raw p | Generated Holm p |
|---|---:|---:|---:|---:|---:|
| Angular/geometric | +0.0033 | −0.0042 | 4/5 | 0.2500 | 0.250 |
| Indoor | +0.0092 | +0.0170 | 4/5 | 0.1250 | 0.250 |
| Natural | −0.0074 | −0.0032 | 0/5 | 0.0625 | 0.250 |
| Far away | −0.0192 | −0.0224 | 0/5 | 0.0625 | 0.250 |

For the generated OPA images, the posterior cluster scored higher on the indoor attribute in 4 participants. The anterior cluster scored higher on naturalness and distance in 5 participants for each attribute. These directions agree with the two sets of attributes reported in the authors' human evaluation, while correspondence to the original cluster numbers and anatomical equivalence remain unestablished. The mean difference in angularity had opposite signs for natural retrieval and generation. Predicted target-cluster responses increased relative to the seed-matched baseline by +0.411 for posterior OPA and +0.481 for anterior OPA. Increases were larger for the target than for the other cluster in 4/5 participants for posterior guidance and 5/5 for anterior guidance.

## Integrity checks and outputs

We verified that all 750 new images (5 participants × 6 conditions × 25 seeds) were 512×512 RGB PNGs. Checks covered the initial latent SHA-256 of the seed-matched baseline, the 37,500 step records across all images, and finite, nonzero gradient corrections. We also applied CoCa classification to the existing set of 75 images. Natural-image results comprise 24,201 unique IDs and 26,765 rows across the 5 participants. The maximum absolute difference from ROI means recomputed from the cache in 64-bit precision was less than 0.000002. We independently recomputed accuracy for the 5 participants × 4 categories × 4 ranked subsets from the image-level CSV and verified agreement.

In the local `runs/replication/` directory, `targets.json` contains the voxel columns and OPA coordinates fixed before generation, `natural.csv` and `generated.csv` contain image-level scores, and `shared_test.csv` compares predicted with measured responses to shared natural stimuli. Participant-level results and statistics are in `report/category.csv`, `opa_attributes.csv`, `predicted_gains.csv`, and `subject_statistics.json`. The `report/voxel_maps.pdf` file contains the category masks, OPA clusters, and test Pearson r² for all 5 participants. The `report/*_categories.jpg`, `*_OPA.jpg`, and `sub-01_FFA_OFA.jpg` files are panels ordered by measured or predicted responses.

## Estimates for expansion to the original paper's scale

These pilot-era estimates cover the four broad categories and the two OPA clusters, assuming the same ROIs, guidance scale, and generation settings as the pilot.

| Scope | Target | Reusable | Additional generations |
|---|---:|---:|---:|
| 5 participants × 4 categories × 1,000 images | 20,000 | 500 | 19,500 |
| 5 participants × 2 OPA clusters × 500 images | 5,000 | 250 | 4,750 |
| Total | **25,000** | **750** | **24,250** |

Generation took 9.49 GPU seconds per image on average (median 9.37 seconds). The additional images were estimated at 31.96 hours across two balanced GPUs, or 33.25 hours at observed throughput (750 images in 61.7 minutes, including workload imbalance and concurrent natural-image evaluation). This is approximately 64–67 GPU-hours. The pilot's Vast API rates for both GPUs were USD 0.88 per hour for base rental and USD 1.1813 per hour with storage. Estimated generation costs were USD 28.1–29.3 for base rental and USD 37.7–39.3 including storage. Actual charges depend on rates, transfer, and evaluation time. [Vast billing components](https://github.com/vast-ai/docs/blob/main/guides/reference/billing.mdx)

The counts above exclude additional FFA–OFA generation, Food, and new unconditional baselines. To provide unconditional baselines for all 1,000 seeds, **975 additional images** beyond the existing 25 could be generated once and shared across participants. Existing data contain 50 guided images from Sub-01 compatible with a separate target of 500 images for each FFA/OFA condition. Extending that target separately to all five participants would require **4,950 additional images** under the same mask and guidance settings. Changing the generation settings, for example to γ=130, would preclude pooling the existing γ=100 samples under the same condition. This run ended at the 25-seed pilot.
