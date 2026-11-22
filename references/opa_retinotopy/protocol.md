# Independent mapping measurements in the frozen OPA partition

We specified this exploratory analysis after the measured H3 results and before extracting pRF values. Use the five original replication-checkpoint partitions and their beta-grid OPA definition, retaining all participants and both hemispheres. Population summaries use participants as the sampling units.

## Align maps and count valid voxels

Use the provider's volumetric paradigm-best, dnhrf, filtered parameters on each participant's 1.778-mm T1w grid. Check affines at the grid corners against the beta reference, the entire higher-visual column mapping against the saved OPA coordinates, and mask membership against the frozen target lists. Use the sign of native x to identify hemisphere.

Require finite eccentricity, angle, centre SD, in-sample R² and extrapolated r2cv, with positive centre SD and a labeled filtered winner. Report the total, voxels with any unfiltered fit, and jointly valid voxels. Count failed fits separately from voxels removed by the release filter.

## Measure cluster differences within each hemisphere

For each cluster, report median eccentricity and excitatory centre SD in degrees of visual angle. Summarize in-sample R², extrapolated r2cv, measured cross-half prediction score, data noise ceiling, and winning paradigm composition.

Summarize polar angle on the unit circle, including mean resultant length. Zero points rightward and 90° points upward. Report the mean lower-field component (−sin angle) across hemispheres and the contralateral component descriptively, reflecting horizontal direction for the right hemisphere. A near-zero resultant makes the mean direction uninformative.

## Participant summaries and tests

Compute posterior minus anterior within hemisphere, then average the two differences equally within each participant. Parameter contrasts require 5 jointly valid voxels per cell and both hemispheres. Coverage uses the full frozen denominator. Require all five participants to have complete data for group inference.

Report eccentricity, centre SD, lower-field component, r2cv, and valid fraction with pointwise participant t intervals and exact two-sided participant sign flips. Apply Holm correction over the five exploratory endpoints. The tests operate at the participant level.

## Sensitivity to count and location

Subsample equal valid voxel counts without replacement within each hemisphere (500 draws, fixed seed) and repeat the parameter comparisons. Inspect centroid separation, fit quality, and winner composition.

Pair valid voxels without replacement within hemisphere, first within 3 beta voxel widths in native 3D. Repeat with the same distance limit, a shared winning paradigm, and absolute r2cv difference ≤ .05. Start with the shortest eligible distances and break ties by column order. Require at least five pairs per hemisphere and report pair counts, centroid differences, distances, and contrasts.

These comparisons describe local overlap conditional on fit validity. The analysis is limited to existing measures of retinotopic position and size in the frozen clusters. Testing an indoor/outdoor mechanism or OOD semantic transfer would require different evidence.
