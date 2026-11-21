# LAION-fMRI BrainDiVE replication protocol

We fixed this protocol before generating the broad-category and OPA images. It follows Luo et al. (arXiv:2306.03089, sections 4 and 7–15), with prompt classification from Appendix §15.

| Source | Pinned version |
|---|---|
| Paper PDF SHA-256 | `76bbf9944563e154ddfdf45e9c4947b9f65057af105e24b0e8ef46d82a8b98b7` |
| Original code | `aluo-x/BrainDiVE@1a42c6e` |

## 1. Encoders and target voxels

Use the existing epoch-100 replication readouts for sub-01, 03, 05, 06, and 07. For each category, take the union of the released parcels and intersect it with the participant's higher-visual voxel axis and the corresponding independent volumetric localizer at z > 2.

The parcel categories are face, place, body, and character, with character serving as the analogue of the original word target. Food remains a possible classifier response. The generated set omits food because a validated localizer was unavailable.

## 2. OPA clustering

1. Intersect the OPA parcel with the place localizer at z > 2 on the same voxel axis.
2. Fit two equally weighted von Mises–Fisher components to the unit-normalized, 512-dimensional readout weight rows, excluding the bias. Use a common concentration of 64, 32 initializations with RNG seed 0, and at most 200 EM iterations. Keep the fit with the highest log likelihood and assign each voxel to the component with the highest posterior probability.
3. Name the clusters posterior and anterior in order of increasing centroid y in native T1w RAS millimetres. Membership comes from the fit in step 2. Keep those labels and the full participant set when reviewing the images.

Before generation, record membership, coordinates, voxel counts, checkpoint hash, and cosine similarity between the fitted centers. Inspect separation along all three anatomical axes. Centroid ordering sets the names, while anatomical organization requires evidence about how the voxels are distributed.

## 3. Image generation

Generate matched seeds 0–24 for each subject and target in the reduced-sample comparison.

| Setting | Value |
|---|---|
| Generator | Stable Diffusion 2.1-base |
| Sampler | DPM-Solver++, 50 steps |
| SAG | 0.75 |
| Prompt / CFG | Empty prompt / 0 |
| Brain guidance scale | 100 (released-code recommendation) |

Match each guided image to the saved unconditional control with the same noise. Reuse an image from a narrower parcel only if the complete target mask and generation settings match. Use the existing combined FFA–OFA experiment and its four independent scores.

## 4. Classification and image ranking

Score each image against all 37 Appendix prompts with OpenCLIP CoCa ViT-L/14 LAION-2B. Assign the category of the single prompt with the highest normalized cosine similarity.

| Image set | Ranking score |
|---|---|
| Generated PNGs | Predicted target response from the guiding encoder |
| Natural images | Measured beta in the same voxels, averaged over repeats after train-session normalization |

Use the full replication cache (training and shared test images) for descriptive natural retrieval, independently of checkpoint selection. Report all candidates and the paper's ranked fractions. Round counts up and break ties consistently by image ID or seed.

The primary category comparison is classification accuracy for the top 10% generated versus the top 1% natural images. The secondary comparison uses the top 20% and 2%, respectively. For the full generated set, also report target hits against matched-seed unguided controls and predicted target-response gains.

## 5. Statistical analysis

Compute and report effects for each participant, then average the five participants equally. For the primary category tests, use two-sided exact paired sign flips and apply Holm correction across the four contrasts.

For OPA, use all seeds and compute posterior minus anterior differences in each of the four prespecified CoCa attribute scores below. Apply Holm correction across the four attributes. Report the measured-beta top-1% natural retrieval for each cluster descriptively.

For FFA–OFA transfer, identify the guiding participant and the four held-out participants whose encoders score the same images. Treat participants, seeds, and human raters as distinct sampling units. This protocol uses existing fMRI measurements and automated image scores.

## 6. Frozen inputs and probe identity

The five-subject target manifest is `runs/replication/targets.json` (SHA-256 `3008d72cb8a5e54eee03d478acfdcbd9242529c7ee178047773161042a577fdf`).

### CoCa probe

| Field | Pinned value |
|---|---|
| OpenCLIP | 4.2.2 |
| Architecture | `coca_ViT-L-14` |
| Weights | `laion2b_s13b_b90k` |
| Hugging Face revision | `74207cb7fde8eafc9864451ebd332fa8e75b150f` |
| SHA-256 | `73725652298ad76ed2162caffdae96d8653a05d7a29b6281103e4df81d0ff8ea` |

### OPA attribute prompts

For each attribute, subtract the second prompt's cosine similarity from the first.

| Attribute | First prompt | Second prompt |
|---|---|---|
| Angular | a photo of angular geometric shapes | a photo of rounded organic shapes |
| Indoor | a photo of an indoor scene | a photo of an outdoor scene |
| Natural | a photo of a natural scene | a photo of a man-made scene |
| Distant | a photo of a distant scene | a close-up photo of a scene |
