# Exploratory checks of the archived OPA interaction

We specified these exploratory checks after seeing H3 and before examining the sensitivity results. Use the frozen masks and existing measurements. The earlier analysis retains its five-image floor in each exclusive class, its primary OOD family, and its two-sided decision rule.

## Participants, images, and caption thresholds

Reconstruct H3 by source and participant. On OOD, remove each participant in turn, then remove each eligible image in turn jointly for all five participants. Keep class definitions fixed. Repeat with required mentions of 1, 2, 3, 4, and 5 of five human captions, using the same two dictionaries and exclusions. Archive IDs, labels, counts, and all estimates, marking nonestimable cells.

Draw 10,000 bootstrap samples stratified by cue class with common image indices across participants. Report percentile intervals per person and for the fixed-five mean. For fixed images, report the participant t interval. Show individual points and group t intervals for estimable sources.

## Anatomy, repeats, and normalization

Use native RAS x sign to identify hemisphere in lateral OPA. Compare left-only, right-only, and equally weighted hemispheres. Compare bilateral H3 with 1,000 deterministic draws of equal voxel counts without replacement per cluster and participant. Record mask and checkpoint hashes, disjoint training IDs, partition coverage, and membership recomputed from weights alone.

Reconstruct the 4 OOD repetitions from GLMsingle and split chronologically into presentations 1+3 and 2+4. Report both H3 effects and the between-half Pearson r for posterior minus anterior responses across all 371 images and the 23 selected images. Use the correlations descriptively.

Compare the session train-standardized outcome with unscaled TYPED and session train-mean-centered betas. Account for voxelwise missing data before averaging by region. Weight participants equally regardless of repeat reliability.

## Stimulus composition

Archive the existing curator subtype and the fraction of captions mentioning distant, distance, far, horizon, panoramic, or panorama. Resize images to 128 square pixels and record displayed luminance, RMS contrast, and mean neighboring-pixel absolute luminance difference.

Fit the group indicator with the four standardized continuous covariates. Report participant-wise adjusted coefficients, design rank, and common support. Compute an equal-weight mean over curator subtypes with both classes and list the cell counts.

Naturalness is part of the outdoor group definition. Tabulate natural, nature, wilderness, and wild versus manmade, artificial, and urban as additional proxies from the same captions. Use the full eligible sets. These comparisons are descriptive and leave stimulus attributes confounded.

## Numerical checks

Enumerate all 32 sign assignments and cross-check family-wise Holm with a separate implementation. Keep participants, images, and voxels distinct in the uncertainty estimates. Use pseudorandom seed 20261119. Results are conditional on the sampling schemes.
