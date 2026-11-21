# BrainDiVE Table 1 at paper scale

The primary comparison is top 100/1,000 generated images (γ=130) versus top 54/5,353 natural images. Generated ranks use guiding-encoder predictions, with ties broken by seed. Natural ranks use measured betas, with ties broken by archived lexical image order. The secondary contrasts compare the top 10 of the same 100 seeds at γ=130 and γ=100, and compare the top 100 of 1,000 with the top 10 of the nested first 100 at γ=130. Effects are percentage-point differences in five-way CoCa accuracy, averaged equally across participants.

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

Scene and face show the largest positive means. Text is negative and body has a small positive mean with a CI spanning zero. No contrast is Holm-significant. With five participants, the exact two-sided p floor is .0625 and cannot meet .05. Pointwise t intervals use a separate reference distribution. Group tests do not establish within-person significance. Different source and ranking mechanisms preclude an unqualified label shuffle. Human judgments and fMRI responses to generated stimuli were unmeasured. [Frozen protocol](../protocol.md) · [Statistics guide](https://www.re-vision-initiative.org/statistics)

[Participant scores](participants.csv) · [Denominators](tail_counts.csv) · [Seed uncertainty](seed_uncertainty.csv) · [Disjoint blocks](disjoint_blocks.csv) · [Independent reranking and held-out retrieval](sensitivity.csv)
