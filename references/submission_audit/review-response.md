# Proposed blinded human ratings for FFA/OFA and OPA

No observer data have been collected. The original paper compared highly ranked image panels and reported human choices. CoCa scores and measured betas address separate outcomes. The questions below reflect the research team's review topics and the original methods. The individual OpenReview comments were not verified. [Original study, Supplement §11](https://arxiv.org/pdf/2306.03089) · [OpenReview forum](https://openreview.net/forum?id=9VqMaSjf7U)

## Panels

In the original study, 10 observers per question made 80 judgments (4 fMRI participants × 2 sources × 10 disjoint panels of 10 images). Each comparison was within a source. This design uses the same three-choice outcome but different panel sizes and denominators.

Use seeds 0–24 for FFA, OFA, posterior OPA, and anterior OPA in each of 5 participants (4×5×25=500 items). Do not exclude images based on previous report selection, CoCa scores, or observer responses. Primary generated panels contain the highest-ranked 5/25 images per ROI by guiding-encoder score (20%, matching 100/500). The all-seed sensitivity divides the other 20 into four panels of 5 and weights all five panels equally. The natural reference takes the top 50/5,353 by measured beta (0.93%, approximating 1%) in ten panels of 5. Keep images selected for both ROIs and report their overlap. The retrieval pool includes training stimuli.

Sort stably by participant, ROI, and seed or image ID. Break ties by lower seed or lexical image ID. Register lists, hashes, and versions before recruitment. Use PCG64(20261119) to permute the 50 natural and 20 remaining generated images within participant, source, and ROI. Take consecutive groups of five. Process participants in order 01,03,05,06,07 and ROIs FFA, OFA, posterior, anterior. Keep panels fixed across observers, randomize tile locations, and withhold panels with missing or corrupt files before response collection.

## Questions and blinding

FFA/OFA questions cover **photorealistic faces**, **animals**, and **abstract shapes or lines**, with the latter two unrestricted to faces. OPA questions cover **angular or geometric forms**, **indoor scenes**, **natural environments**, and **scenes viewed from farther away**. Responses are “left,” “right,” or “same.” Skipped responses are missing. The directions are FFA, OFA, OFA and posterior, posterior, anterior, anterior, respectively.

Mask ROI, expected direction, scores, participant ID, rank, hypotheses, and source label. Images may reveal their source. The data manager assigns random IDs after stripping filenames and metadata. Keep layout, area, background, and exposure constant within pairs. Release the ROI key to the analyst after exclusions and aggregation code are locked.

Recruit 10 analyzable adults per question (70 total), one attribute per observer, with language proficiency and normal or corrected vision. Exclude research staff and existing participants. Present 75 judgments per observer (5 participants × [5 generated + 10 natural panels]). For each panel, randomly assign the target to each side for 5 observers. Randomize participant, source, and panel order, allow breaks, and use nonstudy practice including “same.” Retain the allocation and random seed with the data manager. Exclusions are consent withdrawal, duplicate participation, technical failure, or failure to follow the prespecified practice instructions.

## Outcomes

Report percentages of target, opposite, and same choices among valid responses, weighting observer percentages equally within participant, source, and question. Include observer SEM, denominators, and missing counts. The primary effect is the generated−natural difference in oriented target-minus-opposite choice rate (percentage points). Report the 5 paired effects, sign agreement, pointwise 95% t intervals, exact two-sided sign-flip p-values (minimum .0625), and Holm adjustment across 7 questions. The sign test conditions on the shared panels and observers. Report all-seed and leave-one-observer-out checks separately.

Use nominal Krippendorff α, observed pair agreement, and tie rates after decoding left/right to ROI. If α is undefined due to constant responses, give raw counts and agreement. Participant-level panel-block resampling and separate observer/participant block resampling distinguish sources of uncertainty. Only 5 distinct panels per question enter the primary generated comparison. Human choice rates, CoCa scores, and measured beta contrasts remain separate outcomes.

## Ethics and display rights

Submit the recruitment, consent, withdrawal, risks, compensation, data minimization, and retention plans to the responsible IRB or ethics committee. Obtain written approval or a determination of exemption or non-applicability before piloting or recruiting. Confirm natural-image display and transfer rights. If the design uses generated images only, revise and preregister the estimand. [Data access terms](https://laion-fmri.hebartlab.com/data_access.html)

[Korean Law Information Center, Article 15](https://www.law.go.kr/lsInfoP.do?ancYnChk=0&lsId=009628) · [Enforcement Rule, Article 13](https://www.law.go.kr/LSW/lsLinkCommonInfo.do?chrClsCd=010202&lspttninfSeq=75929) · [U.S. OHRP decision charts](https://www.hhs.gov/ohrp/regulations-and-policy/decision-charts-2018/index.html)

[Full design and review record](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/submission_audit/review-response.md)
