# LAION-fMRI BrainDiVE replication protocol

Fixed before generating the broad-category or OPA images. The reference is Luo et al., arXiv:2306.03089, sections 4 and 7–15 with Appendix §15 prompt classification. PDF SHA-256 `76bbf9944563e154ddfdf45e9c4947b9f65057af105e24b0e8ef46d82a8b98b7`. Official source checkout `aluo-x/BrainDiVE@1a42c6e`.

Use the existing replication epoch-100 encoders for sub-01, 03, 05, 06, 07. Intersect each subject's higher-visual axis with the union of the released face, place, body or character parcels and the corresponding independent volumetric localizer z > 2. Character is the word-target analogue. Keep food as a classifier response but omit its generation arm because a validated food localizer is unavailable.

For OPA, intersect the OPA parcel with place z > 2 on the same axis. Fit two equally weighted von Mises–Fisher components to unit-normalized 512-dimensional readout weight rows, omitting the bias. Fix common concentration 64, 32 starts with RNG seed 0, 200 EM iterations maximum, and retain the maximum log likelihood. Assign by maximum posterior. Index clusters by increasing centroid y in native T1w RAS millimetres (posterior then anterior). Coordinates only name the clusters. Record membership, coordinates, voxel counts, checkpoint hash and between-center cosine before generating images. Inspect separation along all three anatomical axes. An ordered centroid difference alone cannot demonstrate anterior–posterior organization. Do not relabel by appearance or select successful participants.

Generate matched seeds 0–24 per subject and target for a reduced-sample comparison. Use the existing 50-step SD 2.1-base DPM-Solver++, SAG 0.75, empty prompt, CFG 0, brain scale 100 (official released-code recommendation). Reuse saved unconditional controls with identical noise. An existing narrow-parcel image qualifies as a broad-category stimulus only if its complete target mask and settings match. Reuse the existing combined FFA–OFA experiment and the four independent scores.

For category classification use OpenCLIP CoCa ViT-L/14 LAION-2B, all 37 Appendix prompts, normalized cosine, and the category of the single winning prompt for every stimulus. Rank generated PNGs by the guiding encoder's target response. Rank natural stimuli by repeat-averaged, train-session-normalized **measured** beta in the same voxel set. Use all images in the existing replication caches (training and shared test combined) for descriptive stimulus retrieval, independently of checkpoint selection. Report all candidates and the paper's fractions, taking the ceiling of each sample count (stable ties by image ID or seed). The primary category contrast compares top 10% generated vs top 1% natural accuracy; secondary top 20% vs 2%. Report all-image target hits vs same-seed unguided controls and predicted target gains.

Summarize each participant first, then take an unweighted mean. Use two-sided exact paired sign flips of the five subject differences and Holm correction within the four primary category contrasts. Report the individual values. For OPA use all seeds for the posterior-minus-anterior contrast on four predeclared CoCa cosine differences: angular/geometric vs rounded/organic shapes, indoor vs outdoor, natural vs man-made, and distant vs close-up scenes. Apply Holm across four attributes. Compare measured-beta top 1% natural retrieval per cluster descriptively. For FFA–OFA, distinguish the guiding subject from the four held-out evaluators of the same images. Subject, seed and human rater are different sampling units. No new human ratings or fMRI acquisition are part of this protocol.

Frozen five-subject target manifest SHA-256 `3008d72cb8a5e54eee03d478acfdcbd9242529c7ee178047773161042a577fdf` (local `runs/replication/targets.json`).

The CoCa probe uses OpenCLIP 4.2.2, architecture `coca_ViT-L-14`, weights `laion2b_s13b_b90k`, HF revision `74207cb7fde8eafc9864451ebd332fa8e75b150f`, SHA-256 `73725652298ad76ed2162caffdae96d8653a05d7a29b6281103e4df81d0ff8ea`. For each OPA attribute subtract the cosine for the second prompt from that for the first.

| Attribute | First prompt | Second prompt |
|---|---|---|
| Angular | a photo of angular geometric shapes | a photo of rounded organic shapes |
| Indoor | a photo of an indoor scene | a photo of an outdoor scene |
| Natural | a photo of a natural scene | a photo of a man-made scene |
| Distant | a photo of a distant scene | a close-up photo of a scene |
