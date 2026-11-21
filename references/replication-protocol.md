# LAION-fMRI BrainDiVE replication protocol

This protocol was fixed before generating the broad-category and OPA images. Reference: Luo et al., arXiv:2306.03089, sections 4 and 7–15, including Appendix §15 on prompt classification.

- **Paper PDF SHA-256:** `76bbf9944563e154ddfdf45e9c4947b9f65057af105e24b0e8ef46d82a8b98b7`
- **Original code:** `aluo-x/BrainDiVE@1a42c6e`

## 1. Encoders and target voxels

- **Encoders:** Existing replication epoch-100 readouts for sub-01, 03, 05, 06, and 07.
- **Category masks:** Intersect each subject's higher-visual axis with the union of the released face, place, body, or character parcels and the corresponding independent volumetric localizer at z > 2. Character is the word-target analogue.
- **Food:** Retain food as a possible classifier response, but omit food-guided generation because no validated food localizer is available.

## 2. OPA clustering

- **Voxel selection:** Intersect the OPA parcel with place z > 2 on the same axis.
- **Clustering:** Fit two equally weighted von Mises–Fisher components to unit-normalized, 512-dimensional readout weight rows, excluding the bias. Use common concentration 64, 32 initializations with RNG seed 0, and at most 200 EM iterations. Retain the maximum-log-likelihood fit and assign voxels by maximum posterior.
- **Anatomical labels:** Order clusters by increasing centroid y in native T1w RAS millimetres (posterior, then anterior). Coordinates determine the labels only, not cluster membership.
- **Checks before generation:** Record cluster membership, coordinates, voxel counts, checkpoint hash, and between-center cosine. Inspect separation along all three anatomical axes. An ordered centroid difference alone does not establish anterior–posterior organization. Do not relabel clusters by image appearance or select participants based on results.

## 3. Image generation

Generate matched seeds 0–24 for each subject and target in the reduced-sample comparison.

| Setting | Value |
|---|---|
| Generator | Stable Diffusion 2.1-base |
| Sampler | DPM-Solver++, 50 steps |
| SAG | 0.75 |
| Prompt / CFG | Empty prompt / 0 |
| Brain guidance scale | 100 (released-code recommendation) |

Reuse unconditional controls with identical noise. A narrow-parcel image can be reused for a broad category only when the complete target mask and generation settings match. Reuse the combined FFA–OFA experiment and the four independent scores.

## 4. Classification and image ranking

- **Classifier:** OpenCLIP CoCa ViT-L/14 LAION-2B, using all 37 Appendix prompts, normalized cosine similarities, and the category of the single highest-scoring prompt for each stimulus.
- **Generated images:** Rank saved PNGs by predicted target response from the guiding encoder.
- **Natural images:** Rank by repeat-averaged, train-session-normalized **measured** beta within the same voxel set. Use all images in the replication caches (training and shared test) for descriptive retrieval, independently of checkpoint selection.
- **Selection:** Report all candidates and the paper's ranked fractions. Round sample counts up; break ties consistently by image ID or seed.
- **Category comparisons:** Primary: top 10% generated versus top 1% natural classification accuracy. Secondary: top 20% versus top 2%. Also report all-image target hits versus matched-seed unguided controls and predicted target-response gains.

## 5. Statistical analysis

- **Unit of analysis:** Calculate participant-level effects, then average the five participants equally. Report individual results.
- **Primary category tests:** Two-sided exact paired sign flips of the five participant differences; Holm correction across the four primary category contrasts.
- **OPA attributes:** Use all seeds to compare posterior minus anterior cluster responses for four prespecified CoCa cosine contrasts: angular/geometric versus rounded/organic, indoor versus outdoor, natural versus man-made, and distant versus close-up. Apply Holm correction across these four contrasts. Describe measured-beta top-1% natural retrieval per cluster separately.
- **FFA–OFA transfer:** Distinguish the guiding participant from the four held-out evaluators of the same images.
- **Scope:** Participants, seeds, and human raters are different sampling units. This protocol includes no new human ratings or fMRI acquisition.

## 6. Frozen inputs and probe identity

**Five-subject target manifest:** `runs/replication/targets.json`

**SHA-256:** `3008d72cb8a5e54eee03d478acfdcbd9242529c7ee178047773161042a577fdf`

**CoCa probe:**

| Field | Pinned value |
|---|---|
| OpenCLIP | 4.2.2 |
| Architecture | `coca_ViT-L-14` |
| Weights | `laion2b_s13b_b90k` |
| Hugging Face revision | `74207cb7fde8eafc9864451ebd332fa8e75b150f` |
| SHA-256 | `73725652298ad76ed2162caffdae96d8653a05d7a29b6281103e4df81d0ff8ea` |

For each OPA attribute, subtract the second prompt's cosine similarity from the first.

| Attribute | First prompt | Second prompt |
|---|---|---|
| Angular | a photo of angular geometric shapes | a photo of rounded organic shapes |
| Indoor | a photo of an indoor scene | a photo of an outdoor scene |
| Natural | a photo of a natural scene | a photo of a man-made scene |
| Distant | a photo of a distant scene | a close-up photo of a scene |
