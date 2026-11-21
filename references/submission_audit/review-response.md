# Proposed blinded human ratings for FFA/OFA and OPA

The original study asked observers to compare highly ranked image panels. This proposal would collect those choices for LAION-fMRI panels, alongside the existing CoCa scores and measured betas. Observer data are still pending. The questions come from the research team's review topics and the original methods. Individual OpenReview comments remain unverified. [Original study, Supplement §11](https://arxiv.org/pdf/2306.03089) · [OpenReview forum](https://openreview.net/forum?id=9VqMaSjf7U)

## Panels

In the original study, each of 10 observers per question made 80 judgments (4 fMRI participants × 2 sources × 10 disjoint panels of 10 images). Each pair came from the same source. The proposed study keeps the three choices and uses the panel sizes below.

Use seeds 0–24 for FFA, OFA, posterior OPA, and anterior OPA in each of 5 participants (4 × 5 × 25 = 500 items). Use the specified ranks and seeds regardless of previous report selection, CoCa scores, or observer responses.

| Panel set | Selection per participant and ROI |
|---|---|
| Primary generated | One panel of the top 5/25 images by guiding-encoder score (20%, matching 100/500) |
| Generated sensitivity | Four panels of 5 from the other 20 images, with all five panels weighted equally |
| Natural reference | Ten panels of 5 from the top 50/5,353 by measured beta (0.93%, approximating 1%) |

The natural pool includes training stimuli. Retain images selected for both ROIs and report their overlap.

### Construct and freeze the panels

Sort stably by participant, ROI, and seed or image ID. Break ties by lower seed or lexical image ID. Use PCG64(20261119) to permute the 50 natural and 20 remaining generated images within participant, source, and ROI, then take consecutive groups of five. Process participants in order 01,03,05,06,07 and ROIs in order FFA, OFA, posterior, anterior.

Register lists, hashes, and versions before recruitment. Use fixed panels across observers and randomize tile locations. Withhold panels with missing or corrupt files before collecting responses.

## Questions and blinding

| Question | Expected panel |
|---|---|
| Photorealistic faces | FFA |
| Animals | OFA |
| Abstract shapes or lines | OFA |
| Angular or geometric forms | Posterior OPA |
| Indoor scenes | Posterior OPA |
| Natural environments | Anterior OPA |
| Scenes viewed from farther away | Anterior OPA |

The animals and abstract-shape questions apply to the full image content. Response choices are “left,” “right,” or “same.” Record skips as missing.

Mask ROI, expected direction, scores, participant ID, rank, hypotheses, and the source label. Images may reveal their source. The data manager strips filenames and metadata and assigns random IDs. Keep layout, area, background, and exposure constant within pairs. Give the analyst the ROI key after exclusions and aggregation code are locked.

## Observer sessions

Recruit 10 analyzable adults per question (70 total), one attribute per observer, with language proficiency and normal or corrected vision. Research staff and existing participants are ineligible.

Present 75 judgments per observer (5 participants × [5 generated + 10 natural panels]). For each panel, randomly assign the target to each side for 5 observers. Randomize participant, source, and panel order. Allow breaks and use nonstudy practice with a “same” example. The data manager retains the allocation and random seed.

Use the prespecified exclusions for consent withdrawal, duplicate participation, technical failure, and failure to follow the practice instructions.

## Outcomes

Among valid responses, report the percentages of target, opposite, and same choices. Weight observer percentages equally within participant, source, and question. Include observer SEM, denominators, and missing counts.

The primary effect is the generated-minus-natural change in the oriented target-minus-opposite choice rate, in percentage points. Report the 5 paired effects, sign agreement, pointwise 95% t intervals, exact two-sided sign-flip p-values (minimum .0625), and Holm adjustment across 7 questions. These tests condition on the shared panels and observers. Report all-seed and leave-one-observer-out checks separately.

After decoding left and right to ROI, report nominal Krippendorff α, observed pair agreement, and tie rates. If constant responses make α undefined, give raw counts and agreement. Use participant-level panel-block resampling and separate observer and participant block resampling to assess uncertainty. The primary generated comparison has 5 distinct panels per question. Report choices, CoCa scores, and measured beta contrasts as separate outcomes.

## Ethics and display rights

Submit the recruitment, consent, withdrawal, risks, compensation, data minimization, and retention plans to the responsible IRB or ethics committee. Obtain written approval or a determination of exemption or non-applicability before piloting or recruiting. Confirm natural-image display and transfer rights. If the design uses generated images only, revise and preregister the estimand. [Data access terms](https://laion-fmri.hebartlab.com/data_access.html)

[Korean Law Information Center, Article 15](https://www.law.go.kr/lsInfoP.do?ancYnChk=0&lsId=009628) · [Enforcement Rule, Article 13](https://www.law.go.kr/LSW/lsLinkCommonInfo.do?chrClsCd=010202&lspttninfSeq=75929) · [U.S. OHRP decision charts](https://www.hhs.gov/ohrp/regulations-and-policy/decision-charts-2018/index.html)

[Full design and review record](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/submission_audit/review-response.md)
