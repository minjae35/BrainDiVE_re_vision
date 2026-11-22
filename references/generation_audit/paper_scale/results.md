# BrainDiVE Table 1 at paper scale

The largest gains in the paper-scale comparison were for scene (+36.91 percentage points) and face (+16.50). The body estimate was +3.14 points with an interval spanning zero, and text was −9.22 points. All Holm-adjusted p-values exceeded .05.

## Comparisons

| Contrast | Difference in five-way CoCa accuracy |
|---|---|
| `paper_scale` | Top 100/1,000 generated images at γ = 130 minus top 54/5,353 natural images |
| `guidance_at_100` | Top 10 of the same 100 seeds at γ = 130 minus γ = 100 |
| `pool_at_130` | Top 100 of 1,000 minus top 10 of the nested first 100, both at γ = 130 |

We ranked generated images by guiding-encoder predictions and broke ties by seed. For natural images, we used measured betas with ties broken by archived lexical image order. The first contrast is primary and the other two are secondary. [Frozen protocol](../protocol.md)

## Participant-level results

Effects are percentage-point differences, with each participant weighted equally.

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

## Inference

With five participants, the smallest two-sided exact p is .0625. The pointwise t intervals use a different reference distribution. These tests assess group-level effects. Generated and natural images were selected and ranked differently, so a label-shuffling test would need separate justification. Human judgments and fMRI responses to the generated stimuli remain unmeasured. [Statistics guide](https://www.re-vision-initiative.org/statistics)

[Participant scores](participants.csv) · [Denominators](tail_counts.csv) · [Seed uncertainty](seed_uncertainty.csv) · [Disjoint blocks](disjoint_blocks.csv) · [Independent reranking and held-out retrieval](sensitivity.csv)
