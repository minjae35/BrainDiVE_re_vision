# Held-out OPA contrasts by official split

The measured OPA interaction was positive in all five participants for the expanded Tau set. For Cluster, effects varied in sign and every participant had a fold below the minimum image count, leaving the Method 2 estimate unavailable. We specified these exploratory analyses after the original OOD result. [Specification](specification.md) · [Original H3 plan](../submission_audit/analysis-plan.md)

## H3 and image eligibility

H3 compares measured OPA responses. For each cue group, compute the posterior minus anterior mean beta, then subtract the outdoor-nature difference from the indoor difference. We normalized betas using training trials, averaged repeats, weighted images equally within each cue, and required at least five held-out images per arm.

| Image source | Cue rule |
|---|---|
| Shared images | Whole-word matches in at least two of five human captions |
| Participant-unique images, added in the expanded scope | Matches in at least two of three captions |

Both scopes require exactly one cue. The regular pools contain 1,121 shared and 4,712 unique images per participant. [Caption labels](results/caption_index.csv.gz) · [Test indices](results/test_index.csv.gz)

## Fit OPA within each split

We verified official IDs against disjoint train and test caches. For each split, we fit two vMF components to normalized 512-dimensional weights from the fixed epoch-100 checkpoint. We used the higher-visual encoder columns in the independently place-localized OPA parcel at z > 2. The cluster with lower centroid y in native RAS was called posterior. The fit and labels used readout weights and coordinates, with captions reserved for scoring the test contrast.

The replication partition's training images overlapped with 940–951 Tau, 465–1,284 Cluster, and 930–955 Random test images per applicable fold. Those splits use their own masks. The 371 OOD images had 0 overlap, allowing both a replication-mask comparison and a separate refit. [Fold effects and simple effects](results/folds.csv) · [Voxel memberships](results/masks.csv.gz)

## Results

| Method | Scope and support | H3 mean [95% participant t CI] |
|---|---|---:|
| 1 · Tau | Shared: 4/5 estimable. Expanded: 5/5 estimable and positive. | Expanded +0.159 [0.090, 0.228] |
| 2 · Cluster | Shared: 5/25 eligible. Expanded: 20/25 eligible, four per participant. | Unavailable |
| 3 · OOD, replication mask | Original 371-image test pool, 11 indoor and 12 outdoor-nature. | +0.275 [0.189, 0.361] |
| 3 · OOD, full-pool training mask | Refit from 5,833 training images. Same 23 test images and five participants, all positive. | +0.277 [0.188, 0.366] |
| Random benchmark | Shared: 10/25 eligible. Expanded: 25/25 eligible, all five participant means positive. | Expanded +0.111 [0.054, 0.168] |

### Tau and OOD

Shared-only Tau effects ranged from +.148 to +.438 across the four estimable cells. In expanded Tau, the mean indoor-minus-outdoor-nature effect was +.102 in posterior OPA and −.057 in anterior OPA. Those group means allow different patterns within individuals.

Expanded Tau and refit OOD each gave exact p = .0625 and Holm p = .3125. The correction covers two Tau scopes, two Cluster scopes, and one OOD refit. Missing slots enter the correction as p = 1 only. Random is descriptive. The original OOD test belongs to the earlier H1–H3 family (exact p = .0625, Holm p = .1875). Five participants give 32 sign assignments and a minimum two-sided exact p of .0625. [Participant effects](results/participants.csv) · [Group estimates](results/group.csv)

### Cluster fold coverage

Random and Cluster require all five folds per participant. In expanded Cluster, 14 eligible folds were positive and 6 were negative (−.217 to +.263). Every participant had at least one negative fold and an ineligible fold with two or three indoor images. The five eligible shared-only folds were positive. Averaging only eligible folds would select them by stimulus composition and change the Method 2 estimand.

![Held-out H3 effects and image counts by participant, scope and split](results/fold_support.png)

Gray cells fail the minimum image count. Cluster numbers identify participant-specific folds. [Vector PDF](results/fold_support.pdf)

## Stability of the clusters

Across 12 partitions per participant, ARI against the replication partition ranged from .815 to .986. Within-person median pairwise ARIs ranged from .881 to .963 across 66 pairs per person. The naming rule guarantees bilateral y ordering. Within the left hemisphere of Sub-07 the gap was only 0.39–0.88 mm.

Shared training images, participants, parent parcels, and backbone limit the independence of the partitions. The ARIs quantify repeatability of voxel grouping within this setup. NSD homology and functional generalization require separate evidence. [Stability](results/stability.csv) · [Pairwise comparisons](results/pairs.csv)

## OOD cue coverage

Among 371 OOD images, all four enclosure-by-naturalness cells were empty under the explicit caption rules. The location-by-depth cells were also empty. Of the 23 H3 images, one had a far cue and zero had a near cue. Three coarse curator subtypes contained both H3 classes and covered 16/23 images.

An earlier adjustment for distance mentions and pixel descriptors left a positive mean (+.243). Enclosure, naturalness, distance, and layout remain confounded. Repeat reliability varies by participant (Sub-07 selected-image split-half r = .151). Independent annotations could check coverage on the same images. Matched groups or new data would be needed to test the mechanism. [OOD support](results/ood_support.csv) · [Robustness and repeat reliability](../opa_robustness/README.md)

## Replay

Run from the project root with the existing releases and a new destination. The command uses CPU clustering and measured betas from the existing 60 runs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.opa_methods references/opa_methods/new_results
```

[Encoder results](../generalization/README.md) · [Prior protocol and costs](../submission_audit/priorities.md) · [Full methodological comparison](../submission_audit/README.md)

[Official Generalization Guide](https://www.re-vision-initiative.org/generalization) · [Official split definitions](https://laion-fmri.hebartlab.com/train_test_splits.html) · [Submission instructions](https://re-vision-initiative.org/submission) · [Original BrainDiVE paper and supplement](https://arxiv.org/pdf/2306.03089) · [Initiative scope](https://www.re-vision-initiative.org/replication)

[Full comparisons, checks, and methodological details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/opa_methods/README.md)
