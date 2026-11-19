# Generalization Award evidence audit: fold-local OPA subdivisions

**Finding.** A training-defined OPA subdivision predicted the *direction of a measured semantic interaction* in all five participants under the official Tau split when both shared and participant-unique images were included. Under semantic-cluster holdout, the measurable effects changed sign and each participant lacked a fifth estimable fold. The data support a conditional within-distribution extension; they do not establish generalization across all five held-out clusters. These are exploratory analyses designed with the earlier OOD result known. [Analysis specification](specification.md) · [Original H3](../submission_audit/analysis-plan.md)

## Official methods and outcome

The initiative asks generalization entrants to use Methods 1 and 2; Method 3 is additional. It distinguishes analyses learned on training stimuli from analyses with no fitting step, and notes that highly specific subsets may lack support. Here the parent OPA comes from an independent localizer, but subdivision membership depends on weights learned from fMRI. We therefore follow the **trained-model route**: derive membership on the training side, then measure the ROI-by-stimulus interaction on the held-out side. The previously reported encoder Pearson r² and OLS R² answer a different question. [Official Generalization Guide](https://www.re-vision-initiative.org/generalization) · [Official split definitions](https://laion-fmri.hebartlab.com/train_test_splits.html) · [Encoder results](../generalization/README.md)

| Guide method | Existing evidence before this extension | Status for the H3 neural endpoint |
|---|---|---|
| **1. Independent within-distribution (Tau, 80/20)** | Encoder prediction tested. Earlier shared-image H3 used the fixed replication clusters and Random test rows, not Tau-trained clusters. | Implemented on each official Tau test set. Original five-caption scope: 4/5 people estimable. Prespecified expanded scope: 5/5 estimable, mean **+0.159**. Procedure completed for the expansion; qualified directional support, not significant. |
| **2. Train on four feature clusters, test the fifth, average all five folds** | All 25 encoder fits evaluated; aggregate encoder performance decreased. There was no five-fold H3 score. | All 25 training checkpoints partitioned and test sets inspected. Shared-only: 5/25 cells estimable. Expanded: 20/25, four per person. **No participant has a five-fold H3 mean.** Method attempted; its full H3 summary is not estimable under the locked rule. |
| **3. Standard-to-OOD (optional)** | Frozen replication masks on the independent 371-image OOD pool, 11 indoor and 12 outdoor-nature images, H3 +0.275 [0.189, 0.361], exact p=.0625, Holm .1875. Those masks used the 4,712 unique training images. | New, separate mask from the checkpoint trained on all 5,833 regular images: H3 **+0.277 [0.188, 0.366]**, same 23 OOD images, 5/5 positive. This checks mask dependence on the same measurements; it is not a new biological replication. |
| Random (benchmark) | Encoder random five-fold scores. | Expanded: 25/25 estimable, subject-equal five-fold mean +0.111 [0.054, 0.168], 5/5 positive. Shared-only: 10/25, two per person. Random does not replace Tau or resolve the missing Cluster cells. |

The applicability assessment above is methodological, not an eligibility ruling by the organizers. The submission should present Method 2's support failure explicitly. [Submission instructions](https://re-vision-initiative.org/submission)

### Eligibility, fitting and inference

Each participant's regular pool comprises 1,121 shared and 4,712 unique images. We kept the previously fixed whole-word indoor and outdoor-nature dictionaries, excluded mixed and unmentioned images, required ≥5 test images per side for each person/fold, and used only existing human captions. In the closest comparison, shared images require ≥2 of five mentions. The expanded comparison adds unique images with ≥2 of three mentions: a stricter relative consensus for those images, and a different stimulus mix. Available shared images of different dataset origins are combined within each fold here; the earlier fixed-mask analysis reported each source separately. Counts were computed from IDs and captions before accessing test betas. All exclusions, including failures, can be reconstructed from [the caption index](results/caption_index.csv.gz), [test IDs and stimulus indices](results/test_index.csv.gz) and [the fold table](results/folds.csv).

For each participant/split, official train/test sets were disjoint and matched cache IDs and lengths. The archived configuration and 100-epoch history identified the experiment and fixed checkpoint. Training used only train trials for session normalization; test scores were monitored but did not drive gradient updates or checkpoint selection. Using the fixed replication mask for the current task would have put 940–951 Tau test images and 465–1,284 Cluster test images per fold in that mask's training history (Random 930–955; OOD 0). We used the same independent place-localized OPA parcel (z>2) and higher-visual voxel axis in every split. We fit two vMF components to that checkpoint's normalized 512-dimensional OPA weight rows. Lower native RAS centroid y names the posterior set. No test responses, caption labels or reference assignments enter clustering or naming. Replication memberships were compared only after the partition was fixed. [Checkpoint/partition audit](results/stability.csv) · [Exact voxel memberships](results/masks.csv.gz)

For each included test image we used the actual repeat-averaged, training-session-normalized beta. H3 = (posterior − anterior) on indoor-cue images minus (posterior − anterior) on outdoor-nature-cue images, giving each image equal weight within class. Both regional simple effects are saved per eligible cell. Random and Cluster require all five folds with equal weight per person. Group inference requires all five participants. Intervals are individual 95% t intervals over participant differences (df=4), conditional on the observed images. The expanded Tau test gives exact two-sided sign-flip p=.0625, Holm p=.3125. The new OOD mask gives the same two p values. Holm covers the two Tau scopes, two Cluster scopes and one OOD mask with missing slots reserved as 1 for adjustment. Random is descriptive. The earlier H1–H3 family and its decision are unchanged. Because there are only 32 sign assignments, no two-sided exact test here can attain .05. Shared images, correlated folds and models do not add independent participants. [Participant means](results/participants.csv) · [Group effects and intervals](results/group.csv)

| Participant | Tau shared, indoor/nature | Tau expanded, indoor/nature | Tau expanded H3 | Random expanded, five-fold H3 | OOD, full-pool mask H3 |
|---|---:|---:|---:|---:|---:|
| Sub-01 | 8/5 | 29/32 | +.132 | +.100 | +.299 |
| Sub-03 | 7/6 | 30/34 | +.258 | +.183 | +.325 |
| Sub-05 | 9/4 | 28/30 | +.146 | +.110 | +.329 |
| Sub-06 | 5/7 | 27/37 | +.130 | +.108 | +.278 |
| Sub-07 | 7/6 | 31/30 | +.130 | +.055 | +.155 |

The four estimable shared-only Tau cells were positive (+.148 to +.438). In expanded Tau, mean indoor-minus-nature effects were +.102 posterior and −.057 anterior; individual simple effects did not always have opposite signs. The earlier fixed-mask, shared-source H3 estimates were +.072 in LAION and +.245 in NSD-source images. Those and the Tau estimate concern different groupings of stimuli and different readouts; their differences cannot be assigned to split choice alone.

![Held-out H3 effects and image counts by participant, scope and split](results/fold_support.png)

**Figure.** Each cell shows H3 and the indoor/nature image counts. Gray indicates failure of the minimum count. Cluster numbers refer to official folds for that participant, not a common semantic class across participants. [Vector figure](results/fold_support.pdf)

Expanded Cluster included 14 positive and 6 negative cells, from −.217 to +.263. Each participant had at least one negative eligible fold. The insufficient folds contained only two or three indoor images: Sub-01 Cluster 0, Sub-03 Cluster 1, Sub-05 Cluster 2, Sub-06 Cluster 0 and Sub-07 Cluster 4. Support failures are tied to semantic composition. An average dropping those cells would target a selected set of folds. Conversely, all five eligible shared-only Cluster cells were positive, but these represent just one fold per participant. Neither pattern warrants a complete-grid estimate or a test using the number of cells as n.

### Are the masks comparable?

The parent OPA and voxel coordinates were checked against the frozen manifest. Adjusted Rand index (ARI) compares partitions without relying on their names; Dice measures overlap with the anatomical names held fixed. The table spans all 12 checkpoint partitions per participant. The pairwise median uses the 66 pairs within that participant.

| Participant | ARI vs replication, range | Posterior Dice vs replication, range | Anterior Dice vs replication, range | Between-checkpoint median ARI | Anterior−posterior centroid y range (mm) |
|---|---:|---:|---:|---:|---:|
| Sub-01 | .855–.979 | .962–.994 | .962–.995 | .936 | 7.52–7.84 |
| Sub-03 | .815–.933 | .946–.981 | .956–.985 | .881 | 3.08–3.60 |
| Sub-05 | .909–.975 | .967–.991 | .982–.995 | .950 | 6.19–6.67 |
| Sub-06 | .904–.981 | .967–.994 | .981–.996 | .955 | 1.83–2.11 |
| Sub-07 | .910–.986 | .982–.997 | .968–.995 | .963 | 1.64–1.89 |

Centroid y ordering is guaranteed bilaterally by naming, not independently discovered by this check. The within-hemisphere gaps also had positive signs, but Sub-07 left was only 0.39–0.88 mm. The training sets overlap substantially and share participants, parent parcels and pretrained backbone. High stability supports reliable recovery of similar voxel sets under these fits; it neither identifies an NSD cluster homologue nor forces neural effects to agree across image distributions. [All within-person mask pairs](results/pairs.csv)

## Can OOD separate enclosure, naturalness and depth?

We audited the existing 371-image OOD pool and all five human descriptions per image, with separate explicit-cue dictionaries fixed before inspecting these counts. These are screening proxies for annotation support, not expert labels or new ratings. Scene nouns in H3 (e.g., a kitchen or mountain) were not silently recoded as independent enclosure and naturalness judgments. The archived curator subtype, pixel measures and their earlier adjusted outcomes were reused from the robustness analysis. [All OOD images and axis counts](results/ood_support.csv) · [Earlier controls and repeat checks](../opa_robustness/README.md)

| Explicit axis, ≥2 captions | Pole 1 | Pole 2 | Unknown | Conflicting |
|---|---:|---:|---:|---:|
| Enclosure | indoor 0 | outdoor 1 | 370 | 0 |
| Environment | natural 1 | built 0 | 370 | 0 |
| Viewpoint | near 2 | far 1 | 368 | 0 |

No image received both an explicit enclosure and an explicit environment label. Consequently **all four crossed cells have zero jointly labeled images**; a matched indoor/outdoor × natural/built comparison is unavailable with these proxies. No image had both location and depth labels either. In the 23 H3 images only one had a far cue and none had a near cue. The weaker ≥1 distance-mention proxy used in the earlier control was also absent from the indoor group. These findings concern what people chose to mention. They cannot establish how many of the 371 images actually depict each combination; for a crop, drawing or pattern, the dimension may be inapplicable.

Curator subtype is independent of H3 labeling but coarse. Only 16/23 eligible H3 images fall in subtypes containing both classes, and the cells span only three subtypes. Prior adjustment for distance mentions, luminance, RMS contrast and edge density retained a positive mean (+.243), but neither this regression nor subtype stratification separates enclosure from natural content, scale, perspective, artificial structures or scene layout. Category can drive the cue terms themselves. Precision is also limited: the old OOD H3 participant effect in Sub-07 was −.003 on odd and +.314 on even repeats; its selected-image split-half r was .151. The new OOD coefficient uses the same measured images, so it inherits these limits.

**A design if mechanistic attribution is essential.** Use all 371 OOD stimuli, not only the 23 selected ones. Seek at least three independent adult raters per image (1,113 image-rater records). Blind raters to ROI, captions, outcomes and predictions. Record scene applicability and visibility first, then enclosure (indoor/outdoor/mixed/uncertain), proportion natural vs built with a mixed option, apparent viewing distance to the dominant content (near/intermediate/far/uncertain), presence and extent of artificial structures, object size, open/closed layout, clutter or geometry and confidence. Allow unjudgeable, multiple-depth and non-scene cases. Randomize image order, include all usable images, archive exclusions, report nominal/ordinal agreement and raw vote distributions. Lock agreement rules, minimum independent images per crossed cell, subtype balance and common support before linking to neural data. If support fails, report nonidentification. Annotation of the same images is a measurement audit, not independent confirmation. No ratings were collected. The earlier budget assumes 45–90 s per record, approximately 14–28 rater-hours and USD 250–501 direct pay at USD 18/h, excluding training and platform costs. Secure local ethics approval or exemption determination, consent and stimulus display permission before piloting or recruiting. [Prior protocol and costs](../submission_audit/priorities.md)

## Replication and Generalization Award judgement

| Original finding | Replication on LAION-fMRI | Generalization of the finding |
|---|---|---|
| Encoder and guided diffusion (Figs. 1–3, S.9–S.19) | Participant-specific readouts predicted measured responses and guided generation in four localized categories. The full spatial gradient trajectories and equality of the original NSD scores were not established. | **Evaluated for encoder prediction** in all 60 fits with separate Pearson r² and fixed-prediction R². These scores do not measure selectivity of generated images across distributions. |
| Broad category-guided images (Fig. 4, Table 1) | **Partially**. CoCa top-generated minus top-natural: face +23.7, place +41.1, body −5.3, text −10.2 percentage points. No participant-level Holm significance. Food untested. | **Partially for measured face/place contrasts**, positive in shared LAION and NSD-source images; OOD lacked sufficient face cues. Generation specificity across new split-trained models remains **unclear**. |
| FFA vs OFA (Fig. 5, Table 2) | **Partially** for independent-encoder target increases; relative OFA selectivity 20/20 pairs, FFA 11/20. Behavioral percentages unmeasured. | **Unclear**. Measurable LAION face-vs-shape neural contrast −.032 [−.239,.174]; OOD under-supported. Five common participants produced the 20 model pairs. |
| OPA weight partition (Fig. 6, S.24) | **Partially**. Recoverable weight partitions, with variable anatomical separation. | **Mostly for within-participant partition stability under these refits**. No independent cross-dataset homology or sharp anatomical boundary established. |
| OPA scene attributes (Fig. 8, Table 4) | **Partially** for automated content measures and relative measured responses. Angularity differed in direction between generated and retrieved images. New observer choice rates absent. | **Partially** for indoor-cue vs outdoor-nature-cue measured H3 in Tau-expanded and OOD. **Unclear** across all held-out feature clusters. Mechanism, generated images' actual fMRI responses, and observer-rated preference are separate untested endpoints. |
| Food and its subdivisions (Fig. 7, Table 3) | **Unclear / unassessed**, no validated independent food localizer. | **Unassessed**; missing ROI evidence is not evidence of a null effect. |

In original Table 4, 85–90% of observer responses assigned indoor content to generated images from cluster 1; 83–91% assigned natural content and 88–97% assigned distant content to cluster 2 across four NSD participants. The H3 coefficients here are in normalized fMRI beta units. No conversion from these units to an observer preference rate, or mapping from the original cluster numbers to our native-space labels, has been validated. [Original BrainDiVE paper and supplement](https://arxiv.org/pdf/2306.03089) · [Full methodological comparison](../submission_audit/README.md) · [OPA comparison with original observer choices](../opa_robustness/README.md)

### Before submission

1. **Required for the current claim.** Report the two caption scopes, fold-by-fold support, negative effects and incomplete Method 2 average alongside Tau, the fixed-mask OOD result and the new OOD refit. Retain both Holm families under their own analyses. Give the reviewer the code, counts, memberships and image IDs. An organizer assessment of this restricted endpoint cannot be inferred from simply running all encoder splits.
2. **Required for interpretation.** State the maximum claim as a measured *relative response to two cue-defined image sets*. Neither high voxel overlap nor a positive adjusted contrast identifies the cause. Include the small-sample exact-test limit, fixed image samples, lexical ascertainment, unequal repetition/reliability and pretrained-model overlap. Have the human authors verify the report against the accepted proposal and finalize declarations. The extended scope and every new mask analysis are post-H3 exploratory work.
3. **Optional, only for a stronger claim.** Independent image annotation can test whether crossed and matched scene groups exist. Comparable blinded group choices are needed to claim replication of original Table 4, but the public guide does not impose new human ratings on all submissions. OOD annotation would not fill the missing regular Cluster folds. Any new Cluster labeling would change the estimand and need a separate locked design; lowering the floor or collapsing folds retrospectively is not a remedy. Additional encoder training or diffusion generation has no clear benefit for either support problem. [Initiative scope](https://www.re-vision-initiative.org/replication)

**Reproduction.** From the repository root, using the existing local input releases, point the command at a new destination. Only CPU weight clustering and measurement summaries are performed. The 60 historical training runs, previous H3 outputs and raw image assets are inputs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.opa_methods references/opa_methods/new_results
```
