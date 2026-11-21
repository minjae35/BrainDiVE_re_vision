# Follow-up validation before submission

Observer ratings and independent stimulus annotations can both use the existing image archive without additional GPU time. [re:vision criteria](https://www.re-vision-initiative.org/)

## Observer ratings for Tables 2 and 4

Use the 500 existing images (5 participants × 4 ROIs × 25 seeds) alongside retrieved natural panels. Report choices, ties, observer agreement, and the generated-minus-natural difference within each fMRI participant. Compare top-panel and all-seed results to see whether the FFA finding depends on its top-five panel. [Rating protocol](review-response.md)

The proposed study has 70 observers × 75 judgments = 5,250 judgments. At 30–45 seconds per judgment, 5 minutes for consent and practice, and USD 18/h, the estimated pay is USD 893–1,286. Fees, taxes, and replacement recruitment are separate.

### Matching the original panel count

Matching the original number of independent top-ranked panels at γ = 100 with the same masks would require 5 × 4 × (500−25) = 9,500 additional images. At 9.49 s/image, that is about 25 GPU-hours or 12.5 hours on two 4090s. The historical USD 0.88/h rate gives about USD 11 for compute (USD 15 with storage). A new γ = 130 condition would require all 10,000 images. These designs add image panels for behavioral ratings within the existing fMRI sample. [Pilot throughput](../replication-results.md)

## Independent OOD annotations

Have three blinded coders label all 371 images for faces, animals, abstract shapes, enclosure, naturalness, and distance, with confidence recorded. Fix the agreement criteria, cell minima, covariates, and exclusions before accessing betas. For OPA, match stimuli on object size, brightness, and spatial frequency. Mark comparisons that lack overlap as unidentified. This checks measurement validity in the existing sample. Independent confirmation would require separate stimuli and participants.

At 45–90 seconds per image–rater record, budget 14–28 observer-hours and USD 250–501 at USD 18/h, plus training and fees. Both studies require an institutional determination and stimulus presentation rights before they begin.

[Full design and review record](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/submission_audit/priorities.md)
