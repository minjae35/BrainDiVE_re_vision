# Exploratory cross-encoder ranking check

We wrote this plan after seeing the candidate-pool results and before computing the independent rankings for the four broad categories. The question is how much Table 1 depends on the encoder used to rank generated images.

## Rerank the archive

1. For every archived broad PNG at γ = 100, score the corresponding ROI with each of the four other participants' epoch-100 readouts.
2. Within each guide and target, rank each evaluator's target predictions and average the ordinal ranks equally. Keep the original top fraction, breaking ties by seed throughout. Use the archived natural comparator and CoCa labels.
3. Report the selected-set overlap and CoCa accuracy before and after reranking for each guide and target.

## Matched-baseline gains

For seeds 0–24, subtract each evaluator's predicted response to the matching unconditional PNG from its response to the guided PNG. Standardize each ROI gain by the evaluator's SD of measured ROI means on the 641 shared natural test images. Relative selectivity is the standardized target gain minus the mean of the three standardized off-target gains.

Report directions across evaluators and equal-weight guide means descriptively. The twenty crossed guide–evaluator pairs reuse five people. For seeds 25–99, report ranks only. The readouts share a backbone and training corpus, and their responses to generated stimuli are predictions.
