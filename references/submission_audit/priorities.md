# Follow-up validation before submission

Two proposed analyses address different gaps. Neither requires additional GPU time or new images. [re:vision criteria](https://www.re-vision-initiative.org/)

## Observer ratings for Tables 2 and 4

Use the 500 existing images (5 participants × 4 ROIs × 25 seeds), alongside retrieved natural panels. Report choices, ties, observer agreement, the top-panel and all-seed results, and the generated−natural difference within each fMRI participant. This tests whether humans can distinguish the sets and whether the FFA result depends on its top-five panel. The design budgets 70 observers × 75 judgments = 5,250 judgments, or USD 893–1,286 at USD 18/h, with 30–45 seconds per judgment and 5 minutes for consent and practice. Fees, taxes, and replacement recruitment are separate. [Rating protocol](review-response.md)

If matching the original *number of independent top-ranked panels* were required, the same-mask γ=100 condition would need 5 × 4 × (500−25) = 9,500 additional images. At 9.49 s/image, that is about 25 GPU-hours or 12.5 hours on two 4090s. At the historical USD 0.88/h rate, compute would cost about USD 11 (USD 15 with storage). A new γ=130 condition needs all 10,000 images. Neither design increases the independent fMRI sample or measures responses to generated stimuli. [Pilot throughput](../replication-results.md)

## Independent OOD annotations

Have three blinded coders annotate all 371 images for faces, animals, abstract shapes, enclosure, naturalness, distance, and confidence. Fix agreement, cell minima, covariates, and exclusions before accessing betas. For OPA, compare matched stimuli across object size, brightness, and spatial frequency. Report nonidentification when groups lack overlap. This checks measurement validity in the existing sample. Independent confirmation needs separate stimuli and participants.

At 45–90 seconds per image-rater record, the estimate is 14–28 observer-hours and USD 250–501 at USD 18/h, plus training and fees. Obtain an institutional determination and stimulus presentation rights before either study.

[Full design and review record](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/submission_audit/priorities.md)
