# Candidate-pool sensitivity before the paper-scale Table 1 experiment

This audit uses the γ=100 archive with 25 face/scene candidates and 100 body/text candidates per participant. Scene had the clearest CoCa gain, face had a positive but seed-sensitive gain, and body/text did not reproduce the original positive mean gains. Body changed sign under alternative sampling and natural retrieval. [Subsequent paper-scale experiment](paper_scale/results.md)

## Comparison with BrainDiVE

The paper used 1,000 candidates per broad target and 500 per FFA, OFA, Food, or OPA cluster. Our earlier narrow targets each had 25 candidates per participant. The broad archive contains 1,250 images across five independent LAION-fMRI participants. Twenty-five candidates yield a 3/25 top subset (12%), so one image changes individual accuracy by 33.3 points. For 100 candidates, one selected image changes the top-decile accuracy by 10 points. Food is a possible CoCa class but was not a guiding target because no independent localizer was available.

We used SD 2.1-base, 512² images, 50 DPM-Solver++ steps (second order, midpoint, linspace, lower-order final, epsilon prediction), SAG .75, and an empty prompt with text CFG 0. The pinned community weights and runtime are not byte-verified against the original. Our γ=100 uses eligible higher-visual indices only. The paper's nominal γ=130 used a denominator that included some zero-gradient early-visual voxels. Matching the nominal scale cannot equate the realized gradients. Initial noise used shared integer seeds drawn on CPU in FP32 and cast to FP16. Original private seed lists are unavailable. [Original paper and supplement](https://arxiv.org/pdf/2306.03089) · [Pipeline](../../laion_pipeline/guidance.py)

Generated images were ranked by mean guiding-encoder prediction and natural images by measured mean target beta. The same CoCa ViT-L/14 classifier (`laion2b_s13b_b90k`) chooses the winning prompt among 37 across five classes. The primary natural subset is 54 of 5,353 images. The frozen epoch-100 LAION readouts use 4,712 unique training and 641 shared test images, localized ROIs on the encoder support, and interpolated z>2. Original NSD t cutoffs and LAION z cutoffs are not calibrated to one another.

## Candidate and retrieval sensitivity

We reproduced all 20 participant–category cells, uniformly drew common seeds without replacement, reranked within each draw, and kept the ceiling of 10%. The natural benchmark was fixed. Values are percentage-point gains over natural retrieval, averaged equally across participants. Bracketed subset ranges are empirical 2.5th–97.5th percentiles of 20,000 draws from the archived pools.

| Candidate rule | Face | Place | Body | Word |
|---|---:|---:|---:|---:|
| Full pool (25/25/100/100), observed gain | +23.7 | +41.1 | −5.3 | −10.2 |
| 10 candidates, retain 1, central range | [−16.3, +43.7] | [+41.1, +41.1] | [−39.3, +40.7] | [−42.2, +17.8] |
| 20 candidates, retain 2, central range | [+13.7, +33.7] | [+41.1, +41.1] | [−29.3, +30.7] | [−32.2, +7.8] |
| 25 of 100, retain 3, central range | full pool | full pool | [−25.9, +20.7] | [−28.9, +4.4] |
| Delete one matched seed from full pool, exact min/max | [+23.7, +30.4] | [+41.1, +41.1] | [−9.3, −5.3] | [−12.2, −8.2] |

At 25 of 100 candidates, body and word had positive means in 50.8% and 9.8% of draws, respectively. Deleting one seed preserved all group signs, while several participant signs changed. The four full-pool group p-values were .125, .0625, .6875, and .5625 (Holm .375, .25, 1, 1). Seed resampling leaves the biological sample size unchanged.

Restricting natural retrieval to the 641 held-out shared LAION images retained seven per person and gave gains of +22.9, +51.4, +22.6, and −5.1 points. On body, generated accuracy stayed at 54.0% while natural accuracy fell from 59.3% to 31.4%. This exploratory comparison changes the number and composition of the selected images. It does not isolate leakage. With 1,000 candidates, one hit would change top-decile accuracy by one point. Archived subsampling cannot predict the effect of γ=130 or the accuracy of future candidates. [Subsets](results/subsets.csv) · [Disjoint blocks](results/blocks.csv) · [Natural and deletion checks](results/benchmarks.csv)

## Independent reranking

We scored the 1,250 archived guided images and 25 matched baseline images with all five frozen encoders. Self-scores agreed within .001. The independent ranking averages ordinal ranks across the other four encoders within each guide. CoCa labels, retained fractions, and natural retrieval stay fixed.

| Broad target | Self-ranked gain (points) | Other-encoder-ranked gain (points) | Shared selected images, mean per guide | Independent target gain vs baseline | Independent relative gain |
|---|---:|---:|---:|---:|---:|
| Face | +23.7 | +17.0 | 1.8/3 | +.701 | +2.178 |
| Place | +41.1 | +41.1 | 1.8/3 | +.349 | +1.913 |
| Body | −5.3 | −1.3 | 6.6/10 | +.718 | +2.117 |
| Word | −10.2 | −2.2 | 6.0/10 | +.378 | +1.476 |

The last two columns use the 25 matched seeds. Relative gain subtracts the mean off-target change from the target change after standardizing each by its evaluator-specific measured response SD. Both effects were positive in all 20 pairs for each broad target. The separate FFA/OFA comparisons found positive target gains in 20/20 pairs for both regions and positive relative selectivity in 11/20 for FFA and 20/20 for OFA. Top-five overlaps with independent encoders averaged 3.25/5 and 2.25/5, respectively. These are model predictions. CoCa is an automated endpoint. Shared LAION-family pretraining and unknown image overlap limit independence. No human judgments or fMRI on generated stimuli were collected. [Ranking plan](ranking_plan.md) · [Broad rankings](transfer/rankings.csv) · [Broad gains](transfer/pairs.csv) · [FFA/OFA overlap](results/face_rank_overlap.csv)

## Replay and historical budget

Run from the repository root with `/venv/braindive/bin/python -B -m laion_pipeline.candidate_audit NEW_DIRECTORY` (existing parent required). `/venv/braindive/bin/python -B references/generation_audit/check_runs.py` verifies the private archive and narrow-ROI ranking. For CPU cross-encoder scoring of existing PNGs, set `HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8` and run `/venv/braindive/bin/python -B -m laion_pipeline.candidate_transfer NEW_DIRECTORY`.

The selected prospective design added 20,750 images (750 at γ=100, 20,000 at γ=130). The nested 100-seed comparison separates pool size from scale at the specified settings. A guidance-by-size interaction would require the full crossed design. The historical budget used 9.388 seconds and 413,352 bytes per broad image/record, a $1.1813/hour two-GPU rate, and up to 20% scheduling allowance. The selected design estimated 54.1 GPU-hours, 27.1–32.5 elapsed hours, USD 32.0–38.4, and 8.58 GB before headroom. [Frozen protocol](protocol.md) · [Preflight](preflight.md)

[Inventory check](check_runs.py) · [Epoch-fixed original Table 1 analogue](../submission_audit/results/table1.csv) · [Target and relative responses](../readiness/data/encoder_pairs.csv) · [Existing H3 results](../opa_methods/README.md) · [Retinotopy evidence](../opa_retinotopy/README.md) · [Prior instance-rate and throughput record](../replication-results.md)

[Official source](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37) · [Official guidance note](https://github.com/aluo-x/BrainDiVE/blob/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37/README.md) · [Original execution parameters](https://github.com/aluo-x/BrainDiVE/blob/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37/run_brain_guidance_category.py)

[Full methods, checks, and historical details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generation_audit/README.md)
