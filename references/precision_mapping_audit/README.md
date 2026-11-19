# LAION-fMRI precision mapping이 BrainDiVE 제출에 미치는 영향

2026-11-19 점검. 제출에 필요한 변경은 방법 기술 한 곳과 해석 범위의 명시다. 다섯 참가자의 기존 FFA·OFA·OPA 열과 공식 60개 분할은 현 배포본으로 복원된다. Food를 독립적으로 국소화할 대비는 없으며, OPA의 실내성·자연성·거리 효과를 분리할 새 이미지 라벨도 확인되지 않았다.

## 배포 이력과 비교 대상

11월 18일은 연구팀 공지일로 전달받은 날짜다. 데이터 버킷의 `CHANGES`와 공식 문서는 precision mapping 항목을 **11월 4일**로 기록한다. 패키지의 해당 병합 커밋은 **11월 5일**이다. 현재 `braindive` 설치 메타데이터, 프로젝트 환경 명세 및 점검 당시 upstream HEAD가 모두 `0.2.0 @ cf5f97404f654410db75964210cefe5fa04f9d77`를 가리켰다. upstream의 Python 소스 및 split 데이터 파일 104개의 내용이 설치본과 일치했다. 설치 기록 파일의 11월 17일 시각은 Sub-01 학습 산출물보다 앞선다. 과거 각 실행의 config에는 loader 커밋이 따로 기록되지 않아 당시 버전을 실행별로 증명하는 데는 한계가 있다. [공식 이력](https://laion-fmri.hebartlab.com/release-history.html) · [데이터 버킷 CHANGES](https://laion-fmri.s3.us-west-2.amazonaws.com/CHANGES) · [프로젝트 환경 명세](../readiness/requirements-analysis.txt)

| 영역 | 직전 main 코드 0.1.0 (`cf82765`) → 0.2.0 | 프로젝트에서 확인한 영향 |
|---|---|---|
| 참가자·다운로드 | 버킷 탐색으로 참가자를 열거하던 방식에서 main 5명과 mapping 7명을 명시적으로 구분. `get_subjects()` 기본값은 main. `download_mapping`으로 지도·시계열·raw 등 선택 가능. 지도만 있는 참가자도 로드 가능 | 5명으로 고정한 실험 구성과 일치. Sub-04·08은 main 세션, single-trial beta, 1.8 mm 산출물, object localizer가 없다. |
| ROI·pRF | `get_localizer`, `get_prf`, fitted-mask 접근 및 `get_roi_mask(..., z_threshold=..., res=...)` 지원. 1.5 mm 적합 격자와 1.8 mm beta 격자를 구분 | 현재 코드가 이미 이 API를 사용한다. `mask_source="rsquare"` 축은 beta 격자에서만 유효하다. 업데이트나 변환 불필요. |
| beta·metadata·image ID | 이 버전 변경에서 split 자원·stimuli 모듈·기본 I/O는 동일. 9월 중복 이미지 random split 수정과 pooled split 추가는 별도 이력 | 참가자별 공식 split과 cache를 직접 대조했다. 이번 변경으로 pooled split을 소급 적용할 근거가 없다. |
| Checkpoint | 모델은 프로젝트가 저장한 참가자별 고정 출력 열에 의존 | 아래 축·좌표·ID 점검이 통과했다. 기존 epoch-100 가중치와 평가 파일을 그대로 사용한다. |

[공식 코드 변경 전체](https://github.com/ViCCo-Group/LAION-fMRI/compare/cf82765ced029de81c3bec7254b8cbd6a65e3686...cf5f97404f654410db75964210cefe5fa04f9d77) · [공식 참가자·공간 표](https://laion-fmri.hebartlab.com/dataset_at_a_glance.html) · [기존 checkpoint·평가 벡터 검증](../../laion_pipeline/roi_generalization.py)

## Functional localizer와 Food

공개 S3의 7명별 localizer 및 ROI 파일 목록을 확인했다. 본 실험 참가자마다 볼륨 z 지도의 고유 (task, contrast) 쌍은 26개다. fLoc 14개, intact/scrambled object 3개, pooled/left/right motion 9개다. Sub-04·08은 object task를 제외한 23개다. fLoc의 다섯 범주는 얼굴, 신체, 장소, 물체, 문자다. 두 자극 세트의 집/복도는 장소, 자동차/현악기는 물체 조건이다. run별 effect map에도 음식 조건은 없고 공개 ROI 목록에도 Food는 없다. Sub-01의 fLoc은 7 runs, 나머지 main 참가자는 8 runs다. 공개 raw·전처리 목록에서 mapping-only 참가자의 resting-state (`task-RS`)도 확인했다. [Functional localizers](https://laion-fmri.hebartlab.com/localizers.html) · [실험 설계](https://laion-fmri.hebartlab.com/experimental_design.html) · [실제 공개 localizer 목록](https://laion-fmri.s3.us-west-2.amazonaws.com/?list-type=2&prefix=derivatives/localizers/&delimiter=/)

원 BrainDiVE의 음식 분석은 NSD 참가자별로 앞선 연구에서 식별한 food-selective voxel에 의존했다. 독립적인 음식 대비를 구성할 수 없는 이번 릴리스로 Fig. 7·Table 3 또는 5범주 생성 평균을 채울 수 없다. objects > scrambled는 일반 물체 선택성, 음식 캡션이나 CoCa food 판정은 자극의 속성을 측정한다. 어느 쪽도 개인별 Food ROI의 검증 근거가 되지 않는다. **Food는 미평가다.** Sub-04·08은 localizer 재현성이나 pRF 해부학을 기술하는 별도 질문에는 유용하지만 현재 encoder, 자극별 H3, 집단 p값에 참가자를 추가할 수 없다. [원 논문](https://arxiv.org/pdf/2306.03089) · [기존 결과변수 대조](../submission_audit/README.md) · [공개 beta 참가자 목록](https://laion-fmri.s3.us-west-2.amazonaws.com/?list-type=2&prefix=derivatives/glmsingle-tedana/&delimiter=/)

## ROI·beta·분할 실물 점검

- 다섯 명의 FFA1, FFA2, OFA, OPA, EVC, laiongeneral 마스크와 faceVsOthers·placeVsOthers 지도 각 1개, 총 40개 1.8 mm 압축 NIfTI의 로컬 MD5가 해당 S3 객체 ETag와 일치했다. 원격 ROI 이름의 하이픈은 공식 loader의 BIDS 정규화로 대응시켰다. 25,052개 자극의 master metadata CSV는 바이트 단위로 같았고 로컬 자극 HDF5에는 25,052행이 있었다.
- 5명 × 30세션에서 trial TSV의 run별 beta index, 세션 내 행 순서, NIfTI 4번째 차원, image_name 및 master CSV의 stim_idx 대응을 확인했다. 참가자당 31,856 trial이다. 도움 함수로 읽은 좌표가 아니라 NIfTI affine에서 복원한 좌표를 기존 OPA 하위영역 좌표와 대조했다. beta·mask 격자 모서리의 최대 공간 차이는 0.000052 mm 미만이었다. 이 점검은 헤더·행 매핑·해당 마스크 내용을 대상으로 했다. beta 전체 파일의 원격 재해싱이나 checkpoint 추론을 수행하지 않았다.
- `rsquare`가 유한하고 0이 아닌 축에서 `laiongeneral ∩ ¬EVC`를 복원했다. 통합 FFA는 (FFA1 ∪ FFA2) ∩ faceVsOthers > 2, OFA는 OFA ∩ 동일 대비, OPA는 OPA ∩ placeVsOthers > 2다. 각 ROI의 열이 저장된 정의와 일치했고, 후방·전방 열을 합치면 해당 OPA와 정확히 일치했다. 범주 생성의 `face`·`place`는 해당 범주의 parcel 전체 합집합이며 통합 FFA 또는 OPA 단독과 구분한다. 60/60 cache의 train/test 이름·개수와 voxel 폭, 각 epoch-100 checkpoint의 readout 형상 (voxel 수 × 512)이 일치하고 같은 분할 내 이름 교집합은 없었다. 이는 모든 시각적 유사 이미지나 사전학습 중복의 부재를 뜻하지 않는다.

[검증 코드](check_inputs.py) · [기존 생성 ROI 정의](../../laion_pipeline/replication.py) · [공식 ROI 정의](https://laion-fmri.hebartlab.com/rois.html)

### 임계값이 적용된 격자가 중요하다

공식 parcel은 표면에서 해부학과 localizer를 이용해 수동으로 그린 것이다. 프로젝트는 여기에 볼륨에서 추가 cutoff를 적용했다. 1.8 mm z 지도는 1.5 mm GLM 지도의 삼선형 보간본이다. 배포자가 파일의 `ThresholdCaveat`에 명시하듯 보간값 2에는 native fit의 z=2와 같은 귀무분포가 보장되지 않는다. 현재 보고서의 “Native localizer contrasts at z>2”에는 **계산 격자와 cutoff의 의미**를 밝혀야 한다. 10월의 SPL→SPA redraw 등 문서화된 수정도 FFA·OFA·OPA의 변경과 구분한다. 넓은 place 범주에서 과거의 SPL 정의를 현재 SPA와 바꾸어 쓸 수는 없다. [공식 z-map sidecar](https://laion-fmri.s3.us-west-2.amazonaws.com/derivatives/localizers/sub-03/ses-4BarScreenfLoc/func/sub-03_ses-4BarScreenfLoc_task-floc_space-T1w_res-1pt8_contrast-placeVsOthers_stat-z_statmap.json) · [ROI 변경 이력](https://laion-fmri.hebartlab.com/release-history.html)

탐색적으로 동일한 1.8 mm parcel과 encoder 축을 고정하고, 1.5 mm 지도에서 >2를 적용한 이진 마스크를 최근접 이웃으로 beta 격자에 옮겼다. Dice는 기존 마스크와의 voxel 겹침이다. 이 대안은 native 표면에서 parcel을 다시 그리는 절차까지 모사하지 않는다.

| 참가자 | 기존 FFA / OFA voxel | 기존 OPA → 대안 OPA voxel | OPA Dice |
|---|---:|---:|---:|
| Sub-01 | 293 / 129 | 929 → 866 | .9070 |
| Sub-03 | 349 / 343 | 884 → 823 | .9455 |
| Sub-05 | 275 / 411 | 475 → 445 | .9087 |
| Sub-06 | 326 / 148 | 616 → 577 | .9321 |
| Sub-07 | 287 / 200 | 874 → 799 | .9265 |

FFA Dice .8520–.9195, OFA .8851–.9469. 겹침은 높지만 모든 ROI에서 구성원이 달라졌다. H3 크기·방향이 유지되는지는 이 비교로 결정할 수 없다. fLoc은 본 이미지 시청 과제와 독립적이지만, 그 위에 적용한 공통 voxel 지원 영역에는 main-experiment GLMsingle R² 기반 `laiongeneral` 및 유효-fit mask가 들어간다. fold별 군집 적합의 독립성과 전체 voxel 지원 영역의 독립성을 구분해야 한다. [전체 15개 비교와 포함·제외 수](mask_overlap.csv) · [기존 H3 군집 정의](../../laion_pipeline/opa_methods.py)

제출 Methods에 사용할 문구:

> We intersected participant-specific localizer parcels with a cutoff of 2 on the localizer contrast maps resampled to the 1.778-mm beta grid and restricted them to the encoder voxel set. The cutoff on these interpolated values is descriptive. The localizer was acquired separately, whereas the common voxel support included a main-experiment visual-responsiveness mask.

run별 fLoc의 집·복도 조건은 기존 이미지 시청 과제와 다른 자극으로 장면 반응을 비교할 수 있는 제한적인 후속 기회다. 두 조건이 홀수·짝수 run 및 자극 세트에 묶여 있고 둘 다 건축 환경이므로 H3의 실내 대 야외 자연 대비를 충족하지 않는다. 같은 fLoc를 선택과 검사에 사용하려면 ROI 정의용 run과 평가용 run을 먼저 분리해야 한다. 반복 영상까지 구분하고 Sub-01의 누락 run을 고려해야 한다. 이 비교는 제출 필수 항목으로 삼을 근거가 약하다. [공식 run 구성](https://laion-fmri.hebartlab.com/localizers.html)

## Image Labels와 OPA에 남는 질문

11월 19일 현재 공식 stimulus derivatives 문서, loader 및 공개 버킷의 `stimuli/` 최상위 파일 목록에서 별도의 새 Image Labels 파일·코드북·평정자 정보는 확인되지 않았다. 11월 말은 전달받은 예정 시점이다. 현 master CSV의 열은 image_name, dataset, participant, unique_or_shared, n_reps다. 기존 캡션은 장면을 자유롭게 기술하는 문장이고, 공유 이미지의 segmentation sidecar는 검출된 명사 인스턴스와 위치를 기록한다. 이 자료로 실내/야외, 자연/인공, 근경/원경, 장면 기하·공간 배치의 독립 평정이 제공됐다고 할 수 없다. [공식 stimulus derivatives](https://laion-fmri.hebartlab.com/stimulus_derivatives.html) · [공개 파일 목록](https://laion-fmri.s3.us-west-2.amazonaws.com/?list-type=2&prefix=stimuli/&delimiter=/)

기존 primary H3는 OOD 371장 중 11개 실내 단서 이미지와 12개 야외 자연 단서 이미지에 대한 **실측** 후방−전방 OPA 반응의 조건 간 차이였다. +0.275, 참가자 수준 95% t CI [+0.189, +0.361], 5/5 같은 방향, 양측 정확 p=.0625, Holm p=.1875다. 기존 축별 캡션 기준에서는 enclosure와 natural/built가 동시에 알려진 이미지가 0장이었다. Method 2의 25 folds 중 양수 14, 음수 6, 추정 불가 5이며 계획된 전체 평균은 추정 불가다. 새 mapping은 이 표본 구성이나 독립 참가자 수를 바꾸지 않는다. [주 분석·민감도](../opa_robustness/README.md) · [분할별 자극 지원](../opa_methods/README.md)

라벨 공개 후에는 fMRI 효과를 열기 전에 (1) 이미지 ID·출처·중복 및 371장과 held-out fold별 커버리지, (2) 사람의 직접 이미지 평정인지, 기존 캡션·모델에서 유도했는지, 평가자 간 일치도와 결측 처리, (3) 네 속성 각각의 정의·척도·혼합/해당 없음 처리, (4) 실내/야외 × 자연/인공과 거리·배치의 교차 셀별 **서로 다른 이미지 수**, OOD 유형과 비교군 간 공통 범위를 확인해야 한다. 합의도·최소 셀 크기·제외 규칙을 결과와 연결하기 전에 고정한다. 독립 평정과 충분한 교차 자극이 모두 있을 때에만 같은 참여자의 기존 beta를 이용한 탐색적 교란 통제가 가능하다. 독립 주석은 같은 자극·같은 참가자를 새 독립 표본으로 만들지 않는다. 하나의 장소 범주 라벨만 있거나 결측 셀이 그대로라면 기전은 여전히 식별 불가능하다.

## 제출 판단 및 우선순위

| 영향 | 판정과 조치 |
|---|---|
| 1. 기존 결과에 영향 없음 | 기존 수치, 5명 추론, Food 미평가, Method 2 추정 불가를 유지한다. 입력 매핑과 출력 축의 버전 불일치는 발견되지 않았다. |
| 2. 추가 검증 가능 | 임계값 적용 순서의 마스크 차이를 위와 같이 확인했다. 시야 위치 차이가 핵심 대안 설명이라면, 기존 pRF map으로 두 군집의 편심도·극각·pRF 크기 및 유효 fit 비율을 반구·참가자별로 비교할 수 있다. pRF는 시야 선호를 측정하며 장면 깊이나 실내성을 직접 측정하지 않는다. 휴지기 연결성은 별도 질문이다. |
| 3. 중요한 한계 해소 가능 | **조건부**로 새 독립 이미지 라벨이 OPA 의미 교란을 검토할 수 있다. 네 속성의 기록 방식과 교차 셀을 먼저 확인한다. Food에 해당하는 새 근거는 없다. |
| 4. 수정·재실행 필요 | **제출 Methods 표현 수정은 필요**하다. 기존 ROI와 평가를 바꾸거나 전 실험을 재실행할 근거는 없다. native cutoff에 대한 H3 강건성을 주장하려면 별도의 sensitivity 결과가 필요하다. |

**필수** — 위 Methods 문구와 loader 커밋을 최종 원고에 반영하고, Food를 미평가로, H3를 복합 단서에 대한 비유의 효과로 유지한다. **조건부 선택** — 라벨 공개 후 ID·코드북·교차표 점검을 우선한다(계획치: 연구자 1–2시간, GPU 0시간). 마스크 정의가 결론을 좌우하는지가 심사 쟁점이면 현재 가중치와 beta로 새 parent OPA 안에서 원래 규칙대로 군집을 다시 정의해 H3를 비교한다(설계·검토 포함 반나절 정도, CPU, GPU 0시간; 집행 전 추정). pRF 분석에서는 fitted coverage와 결측에 먼저 주목한다. **불필요** — loader 재설치, mapping 전체 다운로드, 60회 재학습, 새 diffusion 생성, 임의 Food ROI, 표본을 7명으로 확대한 추론.

검증 재현 명령(저장소 루트에서 실행, CSV는 표준 출력): `PYTHONPATH=. /venv/braindive/bin/python -B references/precision_mapping_audit/check_inputs.py`. 실험·체크포인트·기존 보고서는 그대로 보존했다.
