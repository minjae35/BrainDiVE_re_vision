# Candidate-pool sensitivity before the paper-scale Table 1 experiment

In the γ = 100 archive, the scene advantage in CoCa accuracy held when we sampled fewer candidates. The face advantage depended more on the seeds. The full-pool body and text means were negative, and the body mean changed sign with alternative sampling and natural retrieval. [Subsequent paper-scale experiment](paper_scale/results.md)

## Comparison with BrainDiVE

### Candidate counts

| Target | BrainDiVE candidates | LAION-fMRI archive per participant |
|---|---:|---:|
| Broad face and place | 1,000 each | 25 each |
| Broad body and word | 1,000 each | 100 each |

The broad archive has 1,250 images from five independent LAION-fMRI participants. Rounding up the top 10% gives 3/25 images (12%) in face and place, so one hit changes a participant's accuracy by 33.3 points. At 100 candidates, one hit changes accuracy by 10 points.

For the earlier narrow targets we used 25 candidates per participant and target. The paper used 500 each for FFA, OFA, Food, and the OPA clusters. Food remained a CoCa class, and a guidance arm would have required an independent food localizer.

### Generator and guidance scale

We used SD 2.1-base at 512² with 50 DPM-Solver++ steps (second order, midpoint, linspace, lower-order final, epsilon prediction), SAG .75, an empty prompt, and text CFG 0. The community weights and runtime were pinned locally. Byte-level equivalence with the original remains unverified.

Our γ = 100 averages over eligible higher-visual indices. The denominator for the paper's nominal γ = 130 included some early-visual voxels with zero gradients, so the same nominal scale can yield different realized gradients. We used shared integer seeds to draw noise on CPU in FP32, then cast it to FP16. The original seed lists were private. [Original paper and supplement](https://arxiv.org/pdf/2306.03089) · [Pipeline](../../laion_pipeline/guidance.py)

### Image ranking and classification

We ranked generated images by the guiding encoder's mean prediction and natural images by mean measured beta in the target. The primary natural subset kept 54 of 5,353 images. For both sets, CoCa ViT-L/14 (`laion2b_s13b_b90k`) assigned the class of the highest-scoring prompt among 37 prompts over five classes.

The frozen epoch-100 readouts use 4,712 unique training images and 641 shared test images. The target ROIs use the encoder support and interpolated localizer z > 2. The NSD t and LAION z cutoffs are on different scales, with no calibration between them.

## Candidate and retrieval sensitivity

We reproduced all 20 participant–category cells. For each subset, we drew common seeds uniformly without replacement, reranked the candidates within that draw, and kept the top 10%, rounded up. We held the natural benchmark fixed.

The table gives percentage-point gains over natural retrieval, with participants weighted equally. Subset ranges are the empirical 2.5th–97.5th percentiles of 20,000 draws from the archived pools.

| Candidate rule | Face | Place | Body | Word |
|---|---:|---:|---:|---:|
| Full pool (25/25/100/100), observed gain | +23.7 | +41.1 | −5.3 | −10.2 |
| 10 candidates, retain 1, central range | [−16.3, +43.7] | [+41.1, +41.1] | [−39.3, +40.7] | [−42.2, +17.8] |
| 20 candidates, retain 2, central range | [+13.7, +33.7] | [+41.1, +41.1] | [−29.3, +30.7] | [−32.2, +7.8] |
| 25 of 100, retain 3, central range | full pool | full pool | [−25.9, +20.7] | [−28.9, +4.4] |
| Delete one matched seed from full pool, exact min/max | [+23.7, +30.4] | [+41.1, +41.1] | [−9.3, −5.3] | [−12.2, −8.2] |

With 25 of 100 candidates, the mean was positive in 50.8% of body draws and 9.8% of word draws. Deleting one seed changed some individual signs and preserved all four group signs. In table order, the full-pool p-values were .125, .0625, .6875, and .5625 (Holm .375, .25, 1, 1). The participant sample stays fixed during seed resampling.

### Held-out natural images

Restricting retrieval to the 641 shared held-out images kept seven per participant. Gains were +22.9, +51.4, +22.6, and −5.1 points in table order. For body, natural accuracy fell from 59.3% to 31.4%, with generated accuracy fixed at 54.0%. The comparison changes both the number and composition of natural images, so it cannot isolate leakage.

At 1,000 candidates, one hit changes top-decile accuracy by one point. The archived draws describe sensitivity within the γ = 100 pools. Results from the separate γ = 130 paper-scale run are reported in [Paper-scale results](paper_scale/results.md). [Subsets](results/subsets.csv) · [Disjoint blocks](results/blocks.csv) · [Natural and deletion checks](results/benchmarks.csv)

## Independent reranking

We scored the 1,250 archived guided images and 25 matched baseline images with all five frozen encoders. Scores from the original guiding encoder agreed with the saved values within .001. For each guide, we reranked generated images by the mean ordinal rank from the other four encoders. We used the original CoCa labels, retained fractions, and natural retrieval.

| Broad target | Self-ranked gain (points) | Other-encoder-ranked gain (points) | Shared selected images, mean per guide | Independent target gain vs baseline | Independent relative gain |
|---|---:|---:|---:|---:|---:|
| Face | +23.7 | +17.0 | 1.8/3 | +.701 | +2.178 |
| Place | +41.1 | +41.1 | 1.8/3 | +.349 | +1.913 |
| Body | −5.3 | −1.3 | 6.6/10 | +.718 | +2.117 |
| Word | −10.2 | −2.2 | 6.0/10 | +.378 | +1.476 |

### Gains over matched baselines

The last two columns use the 25 matched seeds. For relative gain, we standardized each change by the evaluator-specific measured response SD, then subtracted the mean off-target change from the target change. Both gains were positive in all 20 guide–evaluator pairs for each broad target.

For FFA and OFA, both target gains were positive in 20/20 pairs. Relative selectivity was positive in 11/20 for FFA and 20/20 for OFA. The guiding encoder and independent encoders shared an average of 3.25/5 and 2.25/5 top images, respectively.

The endpoints are encoder predictions and automated CoCa labels. Shared LAION-family pretraining and unknown image overlap limit independence. Human judgments and measured responses to the generated stimuli remain unobserved. [Ranking plan](ranking_plan.md) · [Broad rankings](transfer/rankings.csv) · [Broad gains](transfer/pairs.csv) · [FFA/OFA overlap](results/face_rank_overlap.csv)

## Replay

Run from the repository root and pick a new output directory under an existing parent.

```sh
/venv/braindive/bin/python -B -m laion_pipeline.candidate_audit NEW_DIRECTORY
/venv/braindive/bin/python -B references/generation_audit/check_runs.py
```

The second command verifies the private archive and narrow-ROI ranking. To score the existing PNGs with the other encoders on CPU, use a separate output directory.

```sh
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 /venv/braindive/bin/python -B -m laion_pipeline.candidate_transfer NEW_DIRECTORY
```

## Paper-scale design and budget

The selected design added 20,750 images, with 750 at γ = 100 and 20,000 at γ = 130. Matching the first 100 seeds compares guidance scales at fixed pool size. At γ = 130, the first 100 are also a subset of the 1,000-candidate pool, allowing a pool-size comparison at fixed guidance. A guidance-by-size interaction would require the full crossed design.

The budget assumed 9.388 seconds and 413,352 bytes per broad image and record, $1.1813/hour for two GPUs, and up to 20% scheduling allowance. The estimate was 54.1 GPU-hours, 27.1–32.5 elapsed hours, USD 32.0–38.4, and 8.58 GB before headroom. [Frozen protocol](protocol.md) · [Preflight](preflight.md)

[Inventory check](check_runs.py) · [Epoch-fixed original Table 1 analogue](../submission_audit/results/table1.csv) · [Target and relative responses](../readiness/data/encoder_pairs.csv) · [Existing H3 results](../opa_methods/README.md) · [Retinotopy evidence](../opa_retinotopy/README.md) · [Prior instance-rate and throughput record](../replication-results.md)

[Official source](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37) · [Official guidance note](https://github.com/aluo-x/BrainDiVE/blob/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37/README.md) · [Original execution parameters](https://github.com/aluo-x/BrainDiVE/blob/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37/run_brain_guidance_category.py)

[Full methods, checks, and historical details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generation_audit/README.md)
