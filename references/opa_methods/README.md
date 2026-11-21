# Held-out OPA contrasts by official split

The expanded Tau analysis found a positive measured OPA interaction in all five participants. Cluster effects changed sign, and no participant had enough eligible images in all five folds. The full Method 2 estimate is unavailable. These analyses were specified after the original OOD result and are exploratory. [Specification](specification.md) · [Original H3 plan](../submission_audit/analysis-plan.md)

## Definition and inference

H3 is the measured posterior−anterior OPA beta difference for indoor-cued images minus the same difference for outdoor-nature-cued images. We averaged repeats using normalization fit to training trials, gave images equal weight within each cue, and required ≥5 held-out images per arm. Shared images require whole-word matches in at least two of five human captions. The expanded scope adds participant-unique images requiring matches in at least two of three captions. Both exclude images with both cues or neither. Regular pools contain 1,121 shared and 4,712 unique images per participant.

For each split, we verified official IDs against disjoint train/test caches and used its fixed epoch-100 checkpoint. Two vMF components were fit to normalized 512-dimensional readout weights within the independent place-localized OPA parcel (z>2) on the higher-visual encoder axis. The lower native RAS centroid y defines posterior. Test responses and captions did not inform subdivision. The old masks were not reused across overlapping training sets. Their training had included 940–951 Tau, 465–1,284 Cluster, and 930–955 Random test images per applicable fold, versus 0 for OOD. [Caption labels](results/caption_index.csv.gz) · [Test indices](results/test_index.csv.gz) · [Fold effects and simple effects](results/folds.csv) · [Voxel memberships](results/masks.csv.gz)

## Results

| Method | Scope and support | H3 mean [95% participant t CI] |
|---|---|---:|
| 1 · Tau | Shared: 4/5 estimable. Expanded: 5/5 estimable and positive. | Expanded +0.159 [0.090, 0.228] |
| 2 · Cluster | Shared: 5/25 eligible. Expanded: 20/25 eligible, four per participant. | Unavailable |
| 3 · OOD, replication mask | Original 371-image test pool, 11 indoor and 12 outdoor-nature. | +0.275 [0.189, 0.361] |
| 3 · OOD, full-pool training mask | Refit from 5,833 training images. Same 23 test images and five participants, all positive. | +0.277 [0.188, 0.366] |
| Random benchmark | Shared: 10/25 eligible. Expanded: 25/25 eligible, all five participant means positive. | Expanded +0.111 [0.054, 0.168] |

Random and Cluster require all five folds per participant before averaging. Expanded Tau and refit OOD both gave exact p=.0625, Holm p=.3125. The Holm family comprises two Tau scopes, two Cluster scopes, and one OOD refit, with missing slots set to 1 for adjustment only. Random is descriptive. The original OOD test (exact p=.0625, Holm p=.1875) belongs to the earlier H1–H3 family. Five participants give 32 sign assignments and a minimum two-sided exact p of .0625. [Participant effects](results/participants.csv) · [Group estimates](results/group.csv)

Expanded Cluster had 14 positive and 6 negative eligible folds (−.217 to +.263). Each participant had at least one negative fold and an ineligible fold with only two or three indoor images. The five eligible shared-only folds were positive. An available-case average would select folds by stimulus composition and is not the planned Method 2 result. The shared-only Tau effects were +.148 to +.438 across four estimable cells. Expanded Tau mean simple effects were +.102 posterior and −.057 anterior. Effects need not have opposite signs within each participant.

![Held-out H3 effects and image counts by participant, scope and split](results/fold_support.png)

Gray cells fail the minimum image count. Cluster numbers identify participant-specific folds. [Vector PDF](results/fold_support.pdf)

## Stability and interpretation

Across 12 partitions per participant, ARI versus the replication partition ranged from .815 to .986. The within-person median pairwise ARIs ranged from .881 to .963, using 66 pairs per person. Bilateral y ordering follows the naming rule. The within-hemisphere gap for left Sub-07 was only 0.39–0.88 mm. Shared training images, participants, parent parcels, and backbone limit the independence of these partitions. Stability demonstrates repeatable voxel groupings without establishing NSD homology or generalization of their functional contrasts. [Stability](results/stability.csv) · [Pairwise comparisons](results/pairs.csv)

Across 371 OOD images, no image had both explicit enclosure and natural/built labels, so all four crossed cells were empty. No image had both location and depth labels. Only one of the 23 H3 images had a far cue and none had a near cue. The coarse curator subtypes with both H3 classes covered 16/23 images across three subtypes. Earlier adjustment for distance mentions and pixel descriptors left a positive mean (+.243). Enclosure, naturalness, distance, and layout remain confounded. Repeat reliability also varies (Sub-07 selected-image split-half r=.151). Independent annotations could check stimulus support on the same images, while matched groups or new data would be needed for stronger mechanistic claims. [OOD support](results/ood_support.csv) · [Robustness and repeat reliability](../opa_robustness/README.md)

## Replay

Run from the project root with the existing releases and a new destination. The command uses CPU clustering and measured betas from the existing 60 runs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.opa_methods references/opa_methods/new_results
```

[Encoder results](../generalization/README.md) · [Prior protocol and costs](../submission_audit/priorities.md) · [Full methodological comparison](../submission_audit/README.md)

[Official Generalization Guide](https://www.re-vision-initiative.org/generalization) · [Official split definitions](https://laion-fmri.hebartlab.com/train_test_splits.html) · [Submission instructions](https://re-vision-initiative.org/submission) · [Original BrainDiVE paper and supplement](https://arxiv.org/pdf/2306.03089) · [Initiative scope](https://www.re-vision-initiative.org/replication)

[Full comparisons, checks, and methodological details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/opa_methods/README.md)
