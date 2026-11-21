# Exploratory extension to the official split methods

We wrote this extension after the replication and fixed-mask H3 robustness checks, before inspecting fold-level image counts or neural effects. It tests whether the OPA subdivision procedure carries across splits using fixed epoch-100 checkpoints.

## Refit the clusters

For each participant and official split, fit the original two-component vMF procedure to the normalized OPA weight rows from that split's training checkpoint. Freeze membership and label the clusters posterior and anterior in ascending order of native RAS centroid y. Keep the procedure, threshold, sign, and participant set fixed across fits. Use the replication masks for descriptive comparisons only.

Verify official and cached IDs, disjoint train and test sets, checkpoint provenance, voxel order, and overlap with the replication training set. Report signed-label Dice, label-invariant adjusted Rand, bilateral and within-hemisphere y separations, and within-person agreement across checkpoint pairs.

## Count images before opening betas

Use the original indoor and outdoor-nature dictionaries. The shared-only scope requires at least two matches among five human descriptions. The expanded scope adds participant-unique images with all three released captions and the same two-match rule. That expansion changes both the image population and the number of chances for a match.

Count both-cue and neither-cue images, and retain all images with exactly one cue. Require at least five test images per arm in each participant and fold. For eligible folds, compute indoor minus outdoor-nature mean measured beta in each cluster, then subtract the anterior effect from the posterior effect.

## Combine folds and participants

| Split | Summary |
|---|---|
| Tau (Method 1) | Shared-only and expanded scopes |
| Cluster (Method 2) | Shared-only and expanded scopes, requiring five eligible folds per person |
| Random | Descriptive benchmark, requiring five eligible folds per person |
| OOD | One sensitivity estimate using the checkpoint trained on the entire regular pool |

Weight folds equally for Random and Cluster, with eligibility determined within each fold. Require five complete participants for inference. Use two-sided exact sign flips and pointwise 95% t intervals. Reserve five slots in the exploratory Holm family (two Tau, two Cluster, one OOD), including unestimable slots. The original H1–H3 tests are a separate family. Report stability and image coverage even where H3 is unavailable.

## Audit OOD caption coverage

Use only human captions from the 371 existing OOD images for this support check. Require explicit mentions in at least two of five descriptions. Mark an axis ambiguous if both poles qualify and unknown if neither does.

| Axis | First pole | Second pole |
|---|---|---|
| Location | indoor(s), inside a building | outdoor(s), open air |
| Environment | natural, nature, wilderness, wild landscape | man-made, manmade, artificial, urban, cityscape |
| Depth | close-up, closeup, at close range | distant, in the distance, far away, panoramic, panorama |

These are caption proxies, particularly panorama for depth. Tabulate every crossed cell, unknowns, and coverage within H3. Five images per crossed cell is a coverage screen. Use the fixed vocabulary and treat curator type and image descriptors as context. This audit is limited to counts from existing annotations.
