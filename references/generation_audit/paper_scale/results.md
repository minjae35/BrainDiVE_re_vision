# Prospective BrainDiVE Table 1 comparison

Differences are percentage points in CoCa five-way target classification accuracy. Positive values favor the first condition. The 5,353-image natural pool and guiding readouts were frozen before generation.

| Contrast | Target | Mean | 95% participant t interval | Positive / 5 | Exact p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| paper_scale | face | +16.50 | [+0.79, +32.21] | 4 | 0.1250 | 0.3750 |
| paper_scale | scene | +36.91 | [+26.97, +46.85] | 5 | 0.0625 | 0.2500 |
| paper_scale | body | +3.14 | [-7.64, +13.92] | 3 | 0.5000 | 0.8750 |
| paper_scale | text | -9.22 | [-32.37, +13.92] | 2 | 0.4375 | 0.8750 |
| guidance_at_100 | face | -4.00 | [-15.11, +7.11] | 0 | 1.0000 | 1.0000 |
| guidance_at_100 | scene | +0.00 | [-12.42, +12.42] | 2 | 1.0000 | 1.0000 |
| guidance_at_100 | body | +6.00 | [-21.20, +33.20] | 3 | 0.6250 | 1.0000 |
| guidance_at_100 | text | +0.00 | [-8.78, +8.78] | 1 | 1.0000 | 1.0000 |
| pool_at_130 | face | -3.20 | [-9.91, +3.51] | 1 | 0.2500 | 1.0000 |
| pool_at_130 | scene | -0.20 | [-5.57, +5.17] | 2 | 1.0000 | 1.0000 |
| pool_at_130 | body | +2.40 | [-22.07, +26.87] | 3 | 0.8125 | 1.0000 |
| pool_at_130 | text | +1.00 | [-13.64, +15.64] | 3 | 0.9375 | 1.0000 |

Paper scale compares 100/1,000 generated at γ=130 with 54/5,353 natural images. Guidance compares γ=130 with γ=100 at N=100. Pool size compares N=1,000 with the nested first 100 seeds at γ=130. The latter two families are secondary.

All participant effects and denominators are in participants.csv and tail_counts.csv. Conditional seed intervals and finite-pool variation are in seed_uncertainty.csv and disjoint_blocks.csv. sensitivity.csv separately reports other-encoder reranking and held-out natural retrieval.

With five people the minimum two-sided exact sign-flip p is .0625. No four-category Holm family can meet .05. Pointwise t intervals use a different reference distribution. The group tests provide no within-person significance claim. Generated and retrieved images have different source and ranking mechanisms, precluding an unqualified label shuffle. CoCa outcomes do not measure human judgments or fMRI responses to generated stimuli. [Official statistics guide](https://www.re-vision-initiative.org/statistics)
