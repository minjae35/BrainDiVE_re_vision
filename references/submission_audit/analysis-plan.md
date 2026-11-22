# Outcome-blind analysis specification

This secondary analysis follows `84b3336` and uses existing measurements. At specification, encoder scores and earlier retrieval results were known. The caption partitions and measured-beta contrasts were still blinded. Fix the vocabulary, minimum group sizes, ROI membership, and exclusions in Git before joining the data.

## Test images and measured betas

Use all shared images within each source (641 LAION, 240 NSD, 240 THINGSplus, 371 OOD). Each participant contributes one measured, repeat-averaged response per image. Use held-out rows from the five official Random folds to cover regular shared images exactly once, and use the official OOD test rows for OOD.

Verify that test IDs are disjoint from the training IDs used for normalization and from the replication encoder training IDs used to define the OPA clusters. Compute outcomes from measured betas in the existing broad face/place, integrated FFA/OFA, and posterior/anterior OPA masks.

## Caption cues

Use all five public human captions per shared image. Lowercase the descriptions and match whole words. Count each caption once per concept and require mentions in at least two distinct captions. The cues record what annotators mentioned. Unmentioned properties and photorealism are unassessed.

- F (face cues): face, faces, facial, portrait, portraits, selfie, selfies.
- P (place cues): scene, scenes, landscape, landscapes, room, rooms, street, streets, building, buildings, beach, beaches, forest, forests, mountain, mountains, cityscape, cityscapes, hallway, hallways, kitchen, kitchens, bedroom, bedrooms.
- A (shape cues): abstract, geometric, geometrical, shape, shapes, pattern, patterns, lines, stripes, spiral, spirals.
- I (indoor cues): indoor, indoors, interior, interiors, room, rooms, hallway, hallways, kitchen, kitchens, bedroom, bedrooms, office, offices, bathroom, bathrooms.
- N (outdoor nature cues): landscape, landscapes, mountain, mountains, forest, forests, beach, beaches, lake, lakes, river, rivers, valley, valleys, waterfall, waterfalls.

## Prespecified contrasts

Within source and cue pair, keep every image with exactly one cue. Both groups must have at least five distinct images for feasibility. Record counts and exclusions even when the contrast is unavailable. Weight images equally within each side.

| Hypothesis | ROI difference | Expected higher on |
|---|---|---|
| H1 | Face ROI minus place ROI | F-only images compared with P-only |
| H2 | FFA minus OFA | F-only images compared with A-only |
| H3 | Posterior minus anterior OPA | I-only images compared with N-only |

Compute each participant's ROI-by-image-class interaction in train-normalized beta units before averaging across participants. For H1, report both ROI simple effects to see whether one ROI drives the interaction. H2 concerns face and shape cues in viewed natural stimuli. Animals, face realism, and human preference are outside this endpoint. H3 concerns indoor and outdoor-nature cues, with distance and angularity unassessed.

## Inference

OOD is primary, with a Holm family of 3 two-sided exact participant sign-flip tests. Use a separate Holm family of 9 for the reference domains. Include unestimable slots as 1 for adjustment only. Keep the original cues and OOD as primary even if the image count falls short.

Report all 5 participant effects, sign counts, means, and unadjusted approximate 95% t intervals (df = 4). The minimum exact p is 2/32, above .05. The five participants are the inferential units.

## Table 1 fidelity check

Reproduce the original Table 1 rows from stored per-image CoCa labels, the published fractions, and the archived ranking rules (25 face/place, 100 body/text). Compare with the archived pilot and extension tables. Keep food as a classifier output and report Mean5 as unavailable. The fidelity check is separate from H1–H3.
