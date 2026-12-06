# BrainDiVE 연구 재개 보고서

2026년 12월 5일 · Axon · 동결 비교 기준 `a9f208d1a664406759ee636de6da09400d27b45b`

**CPU 데이터 분석과 독립 voxel 축 준비는 완료했다. 첫 재학습 대상으로 독립 functional localizer의 전체 voxel을 권장한다.** 기존 모델은 이 축에서 참가자당 788–1,701개 voxel을 예측하지 못한다. 기존 모델의 성능을 다시 평균내는 방법으로 그 차이를 추정할 수 없다. 또, 공개 GLMsingle TYPED beta를 그대로 사용하는 한 voxel selection의 독립성과 원시 BOLD로부터의 완전한 train/test 분리는 서로 다른 연구 주장이다.

**기존 결과 중 가장 큰 공백은 제안서의 Finding 1 generalization이다.** Tau와 다섯 Cluster에서 encoder를 학습한 기록은 있지만 그 모델로 생성한 이미지의 category specificity는 평가하지 않았다. Replication용 이미지 재채점이나 자연 이미지에 대한 OPA H3 분석으로 이 공백을 채울 수 없다. 모델 가중치 복원, 평가계획 동결과 단일 forward 검증이 GPU 재학습보다 먼저다. 이번 작업에서는 GPU를 할당하거나 학습·생성을 실행하지 않았다.

## 1. 실제 준비한 환경과 입력

| 용도 | 실제 위치와 사용 기준 |
|---|---|
| 동결 연구 | `/engram/nklab/mb4882/BrainDiVE_re_vision`. 코드, 65개 epoch-100 readout, NPZ, 결과, 이미지 기록의 기준. 새 결과는 개인 작업 공간에 기록한다. |
| 공유 원본 | `/engram/nklab/datasets/LAION-fMRI/laion_fmri_data`. CHANGES는 0.1.1까지 표기한다. 파일별 release가 다른 혼합 보관본이다. 옆의 공유 Python 소스는 0.1.0, commit `ec5401f89b18a33d1803a0fe29942eb3341557f5`이다. |
| Supplement | `/engram/nklab/mb4882/datasets/LAION-fMRI_supplement`. 최종 **808개, 149,067,259,553 B**. Engram과 개인 staging에 있는 최종 Manifest SHA-256은 `7e2f815d169d3cf7970151737c660cf110831eb7f19614326b4c2d7b6347a7a3`. 이전 808행 최종 검증의 상태·파일 신원·SHA를 확인했다. 65개 pRF map에는 독립적인 역사적 SHA도 있다. 나머지의 다운로드 시점 관측 SHA를 역사적 SHA로 사용하지 않았다. |
| 활성 데이터 | `/share/nklab/users/mb4882/braindive_axon/views/research`. 연구 입력 1,357개 경로. 4개 교정 embedding, v0.3.0 labels 4개, EVC 5, SPA 5, beta-grid fLoc 40, native threshold 감사 20, OPA pRF 130, 추가 GLM 보조 600을 포함한다. GLM 보조는 공유 151개와 합쳐 751개, primary beta·trial 표는 150쌍이다. |
| 구 embedding 비교 | `views/base-v1`. 753개 경로. 동일한 loader와 split, 호환되는 연구 ROI를 사용하고 embedding 4개는 공유 v1을 가리킨다. 이름의 v1은 **embedding 버전**이다. 이 경로가 vast.ai의 모든 입력을 당시 바이트 그대로 복원했다는 뜻은 아니다. |
| 파일별 추적 | `catalog.tsv`에 논리 경로, 물리 경로, 그룹, 버전, S3 URI, ETag, 크기, 가용 SHA 두 종류, inode·mtime·ctime, 검증 근거를 기록했다. `shared-archive.tsv`에는 공유 원본 2,309개 파일 전체와 S3 대조 후보가 있다. 출처 미상 파일에는 추정 URI를 넣지 않았다. 현재 분석에 필요 없는 세션별 그림, 철회·변경된 구 ROI와 분할지도는 물리 원본으로 보존한다. |
| Loader와 Split | 연구 시점에 감사된 **0.2.0 @ cf5f97404f654410db75964210cefe5fa04f9d77**. upstream 사본에서 104개 Python·split 파일 및 pyproject를 Git blob 기준으로 검증한다. 프로필마다 별도 XDG 설정을 사용한다. 수정된 Random split을 포함해 사용한 65개 train/test ID 목록의 해시와 순서를 `splits-and-axes.tsv`에 기록했다. 공식 split을 새 embedding으로 다시 만들지 않는다. |
| 작업 공간 | `braindive_axon/worktree`는 동결 커밋에서 꺼낸 연구 코드와 테스트의 작업용 사본이다. 기존 절대 `/workspace` 경로를 교체하고 레거시 encoder의 출력·cache를 `outputs/<profile>/legacy-method`로 분리했다. 원저자의 encoder와 diffusion 모듈을 `1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37`에서 복원해 보관 SHA와 대조했다. |
| 실행 환경 | `axon-python`이 실제 `braindive` Conda Python 3.11.13을 사용한다. 개인 launcher에서만 Axon의 CPython 3.11 공용 라이브러리를 연결했다. NumPy 1.24.3, pandas 2.0.3, SciPy 1.10.1, h5py 3.7.0, NiBabel 5.2.1, PyTorch 2.4.1+cu121에서 CPU 검증을 수행했다. NiBabel은 공식 5.2.1 태그의 런타임 소스를 Git blob에 대조했고 upstream 빌드 템플릿으로 버전 파일을 생성했다. `cpu-modules`의 loader 배포 메타데이터는 보관된 pyproject에 기초한다. 역사적 Python 3.12.16 환경과 수치·CUDA 동등성은 별도 검증 대상이다. |

실제 발견한 호환성 문제는 **같은 공유 Dataset 안에서도 ROI 파일명 규칙이 참가자별로 달랐다는 점**이다. 예를 들어 sub-03 공유 파일명에는 `label-FFA-1`, `label-laion-general`이 남아 있고 고정 Loader는 `FFA1`, `laiongeneral`을 찾는다. Loader 자체의 `bidsify_local_key`로 조회 이름만 정규화했다. 물리 파일명과 S3 URI는 원형으로 기록했다. 이미지 HDF5도 현재 S3의 `stimuli/images/`와 Loader의 `stimuli/` 경로 차이를 같은 방식으로 처리했다. 두 프로필은 개별 파일을 가리키는 링크다. 이를 통해 원본 권한이 상승하거나 쓰기 방지가 강제되지는 않는다. 제공한 읽기 검증기는 원본을 읽기 모드로 열며, 두 프로필에서 downloader를 실행하면 안 된다. 저장소 사용률은 Engram 94%, 가용 약 2.4 TiB였다. 새 데이터 payload를 복사하거나 다시 받지 않았다.

공유 원본 중 이전에 크기만 확인했던 primary beta 150개와 stimuli HDF5 1개(**179,947,599,310 B**)는 이번에 처음으로 내용을 검증했다. 151개 모두 보관된 S3 multipart ETag와 일치했고 각 파일의 SHA-256을 기록했다. Stimuli HDF5와 영상 순서를 정의하는 metadata CSV는 기존 SHA-256과도 일치했다. `catalog.tsv`의 최초 판정 `same_size_unverified`에 대한 최종 근거는 물리 경로로 연결하는 아래 검증표다. 일상적인 `verify`는 이 표의 해시, Loader 설정, 카탈로그와 실파일 신원을 검사한다. [151개 공유 파일의 검증표](/share/nklab/users/mb4882/braindive_axon/base-verified.tsv)

## 2. CPU에서 확인한 연구 경로

* 실제 Loader에서 참가자 01·03·05·06·07의 **150개 세션, 159,280 trial**을 읽었다. 각 세션에서 run마다 재시작하는 `beta_index`에 선행 run 길이를 더한 값, TSV 행, `session_trial`, NIfTI 4차원 길이, trial label, master metadata의 `stim_idx → image_name`가 일치했다. sub-04·08은 mapping 전용이다.
* 5개 replication cache와 60개 generalization cache에서 train/test 이름의 중복·교차 및 공식 목록과의 차이를 검사했다. 65개 epoch-100 체크포인트에서 `final_1_higher.weight`의 폭과 512차원 입력을 확인했다. 각 참가자의 **실제 학습 이미지와 저장 beta 한 행을 원래 HigherVisualDataset으로 묶어** 유한한 3×224×224 입력을 얻었다. 이 검사는 encoder의 가중치를 통한 이미지 추론까지 포함하지 않는다.
* `independent_grid.py`는 beta NIfTI 헤더를 기준으로 parcel·fLoc·EVC의 3D shape와 모서리 RAS 오차(<0.001 mm)를 검사한다. 4개 범주의 parcel과 res-1pt8 fLoc z>2를 각각 교차한 뒤 합치고 retinotopic EVC를 제외한다. 이 과정은 laion-general이나 평균 R²를 읽지 않는다. C 순서의 전체 공간 voxel index를 `axes/`에 저장했다. 새 축에서 실제 beta 두 volume을 추출했고, 별도 HDF5 확인에서 5명 ses-01의 R²·HRFindex 행 매핑 및 표본 voxel의 첫 두 trial을 NIfTI와 대조했다(허용 절대오차 10⁻⁶). 나머지 세션의 모든 HDF5 값을 다시 읽지는 않았다.
* 저장 NPZ의 `chosen[fold]`는 M∪I에서 voxel별로 계산된 결정이다. 실제 union의 두 부분과 보관 mask를 원소별 대조하고 각 NPZ의 역사적 SHA를 확인해 **고정 outer split 65개의 S∩I**를 `outer-repeat-selection.tsv`에 등록했다. 새 inner split에서 이 mask를 사용하면 validation 정보가 들어가므로 그 경우는 FIT에서 다시 계산해야 한다.
* 기존 통계 replay는 원래 `references/final_report/results/cluster.csv`를 찾지 못했다. 비공개 백업 tar에서 그 표만 역사적 SHA로 확인해 임시 읽기 경로로 제공했다. 원래 replay가 계수·효과와 다중비교 결과를 재현했다. Working Draft에서 대조 과제로 남겨 둔 생성 수량도 키별로 확인했다. 22,000개 고유 `subject,target,γ,seed`에서 γ=130은 20,000개다. γ=100의 2,000개는 기존 1,250개와 추가 750개다. 따라서 추가 작업의 20,750개와 전체 scoring의 22,000개가 모두 맞다.
* 코드 검토 중 shuffle control의 `beta_order`가 음수 인덱스와 양수 인덱스를 함께 받아 같은 실제 beta 행을 두 번 선택할 수 있음을 발견했다. 작업 사본에서 정확히 0…N−1의 정수 순열을 요구하도록 수정했다. 보관 실행의 NumPy 순열에는 이 오류가 적용되지 않는다. affine·voxel·trial 순서, train z-score의 test 교란 불변성, permutation 및 기존 metric 테스트를 실행했다. 또 기존 OPA 반복 helper는 두 번째 축 길이를 4로 고정해 12회 반복된 LAION 자극을 읽으면 범위를 벗어났다. 등록된 영상별 반복 수로 배열을 잡고 개수 초과를 즉시 검출하도록 작업 사본을 수정했다. 기존 4회 중심 OOD 분석의 결과를 바꾸는 근거는 없으며, 4회·12회 혼합 및 불일치 fixture를 추가했다.

| 참가자 | 기존 M | 독립 full I | I 중 기존 축 밖 | 기존 replication train repeat 기준을 I에 적용한 수 |
|---|---:|---:|---:|---:|
| sub-01 | 9,248 | 4,500 | 880 | 2,071 |
| sub-03 | 8,384 | 5,723 | 1,701 | 2,776 |
| sub-05 | 8,188 | 3,935 | 1,051 | 1,959 |
| sub-06 | 8,102 | 4,386 | 788 | 1,896 |
| sub-07 | 7,807 | 5,332 | 1,629 | 2,149 |

경로 및 버전 확인, 데이터 smoke, 보관 통계 재생은 아래 명령으로 실행한다. 첫 명령은 가벼운 신원 검사다. 내용 자체가 바뀐 파일은 그 파일의 ETag/SHA와 provenance를 다시 확인해야 한다. 일반 실행에 808개 전체 해싱은 필요하지 않다.

```bash
cd /share/nklab/users/mb4882/braindive_axon
./axon-python "$PWD/integrate.py" verify research
./axon-python "$PWD/smoke.py"
./axon-python "$PWD/replay_old.py"
BRAINDIVE_PROFILE=base-v1 ./axon-python -c 'import laion_fmri as d; print(d.__version__, d.get_data_dir())'
# Axon 터미널에서 같은 CPU smoke를 배치 실행할 때
sbatch --output="$PWD/logs/cpu-%j.log" "$PWD/cpu-smoke.sbatch"
```

## 3. 원논문·제안서·Working Draft와 결과의 대조

9월 15일 제안서는 LAION-fMRI 5명의 개인별 재현을 약속했다. Finding 1은 broad-category specificity, Finding 2는 FFA/OFA에 대한 사람의 속성 판단, Finding 3은 OPA·food 세분화였다. 일반화의 중심은 **Tau와 다섯 Cluster 모델에서 생성한 이미지의 범주 선택성**이고 OOD는 선택적·탐색적이었다. 제안서는 원논문처럼 참가자별 요약을 계획했고, 이후 도입한 집단 검정은 추가 분석이다. 11월 22일 갱신된 Drive Working Draft에는 γ=130 종이 규모 결과와 leakage 한계가 이미 반영돼 있다. 더 이른 로컬 private report의 γ=100 표만으로 최신 초안을 판정하면 결과가 달라진다. [원 제안서](https://docs.google.com/document/d/1ym4kBeJJhmWmWAesQA884SLMBepSepjsNxSPAHw6HSE/edit) · [Working Draft](https://docs.google.com/document/d/1Nd2PPI97MtdWf3WYp0o0OKjHbxBMNBSrG3g2sEKN1oc/edit) · [원논문](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ef0c0a23a1a8219c4fc381614664df3e-Abstract-Conference.html)

| 결과 | 실제 증거 | 유지할 해석과 필요한 재실험 |
|---|---|---|
| Encoder replication | NSD는 주 분석 4명, 약 9,000 unique train/1,000 shared test. LAION은 5명 각각 4,712 unique train/641 shared LAION test. frozen ViT-B/16, 정규화한 512차원 특징, 개인별 linear readout, MSE·AdamW·100 epoch. | 원 모델의 구조와 historical M 결과를 비교군으로 유지한다. 독립 grid에서 5명 재학습 후 signed r, Pearson r², 고정 예측 R²를 대조한다. 참가자 번호 간 대응 관계는 없다. |
| Finding 1, Fig. 4/Table 1 | 37개 CoCa prompt의 최고 점수로 5-way 분류. γ=130의 1,000개 중 상위 100개와 자연 이미지 5,353개 중 상위 54개 비교. 생성−자연은 scene +36.91, face +16.50, body +3.14, text −9.22 pp. 네 Holm p 모두 >.05. | scene·face의 부분적 방향 재현. 기존 모든 이미지와 순위를 보존한다. 수정 encoder의 generation 결과를 주장하려면 새 guide로 다시 생성한다. character/word 정의 차이와 food 미측정을 명시한다. 네 범주 평균을 원논문 Mean5로 해석할 수 없다. |
| Finding 2, FFA/OFA | CoCa 속성, seed·순위 민감도, 다른 참가자의 encoder로 평가한 결과가 있다. 상위 5개 패널과 전체 seed가 같은 결론을 주지 않는다. | 다른 readout도 시각 backbone을 공유한다. 사람의 realism·animal·abstract 선택과 SEM은 확보되지 않았다. 별도 blinded 평가가 필요하다. |
| Finding 3, OPA/food | 단위 길이의 512차원 weight에 vMF 두 성분, centroid의 낮은 native RAS y를 posterior로 지정. 기존 OPA 분할은 재시작에 안정적이다. OOD H3는 indoor 11/자연 야외 12장의 posterior–anterior 상호작용 +0.275, 95% 참가자 t 구간 [.189,.361], exact p=.0625, Holm=.1875. | 자연 이미지를 보았을 때 측정한 제한된 contrast다. 확장 Tau +0.159. Cluster 25개 중 양 14, 음 6, 추정 불가 5. 다섯 명 모두 미충족 fold가 하나씩 있어 완전-grid 평균은 추정 불가. OOD H1/H2도 face cue 한 장으로 미충족. Food localizer, NSD와의 기능적 상동성, 생성 이미지에 대한 fMRI, 원논문 수준의 관찰자 결과는 없다. |
| Encoder generalization | Random, Tau, Cluster, OOD의 참가자 평균 Pearson r²/고정 R²는 각각 .1762/.1704, .1739/.1674, .1165/.0893, .1740/.1317. Cluster 감소는 5명 같은 방향, 여섯 보정 검정 모두 >.05. | held-out 예측의 기술 결과로 유지한다. 독립 축에서 60개 모델을 재학습한다. OOD에서 상관이 유지돼도 절편·스케일 오차가 커질 수 있다. encoder score만으로 생성의 일반화를 판단할 수 없다. |
| pRF 및 threshold | 보관 OPA 3,778 voxel, 유효 pRF 피복 posterior 80.6%, anterior 58.8%. Native z>2 이후 NN resample과 1.778-mm z-map에 직접 >2를 적용한 ROI가 다르다. FFA Dice .852–.920. | pRF·기하학적 설명은 선택적 피복, fit 품질, hemisphere 및 paradigm의 영향을 받는다. 기존 ROI에서의 독립 mapping 측정은 유효한 비교다. 새 cluster에서도 같은 품질 규칙·피복 분모로 다시 계산하고, 컷오프를 효과 크기에 맞춰 고르지 않는다. |

통계는 참가자를 단위로 하고 fold를 먼저 개인 내에서 합친다. 5명 양측 exact sign-flip의 최소 p는 2/32=.0625다. 상관을 제곱하면 부호가 사라지며 순위가 보존돼도 calibration이 틀릴 수 있다. 기존 코드의 ‘OLS R²’는 기울기를 test에서 적합하지 않는 1−SSE/SST이며 음수가 가능하다. 구간은 점별 participant t 구간으로 작은 표본·분포 가정에 민감하다. 효과·분모·참가자별 부호, signed r 및 고정 R²를 함께 제시한다. voxel, 25개 fold, seed 또는 공유 이미지를 독립 참가자로 세지 않는다. finite 점수 평균 시 고정된 voxel 분모와 정의 불가 개수를 함께 낸다. 사람과 자극 집단 모두에 일반화하려면 이미지가 참가자 사이에서 반복됨을 보존하는 교차 재표집/계층모형을 보조 분석으로 둔다. [기존 split 결과](/engram/nklab/mb4882/BrainDiVE_re_vision/references/generalization/README.md) · [논문 규모 분석](/engram/nklab/mb4882/BrainDiVE_re_vision/references/generation_audit/paper_scale/results.md) · [OPA 분석](/engram/nklab/mb4882/BrainDiVE_re_vision/references/opa_methods/README.md)

## 4. 누출 경로와 수정 기준

| 상태·영향도 | 코드 또는 데이터에서 확인한 경로 | 처리 및 완료 기준 |
|---|---|---|
| 확인 · 높음 | `masks.py`의 M = finite/nonzero R2mean ∩ laiongeneral − EVC. **laiongeneral 자체도 LAION 이미지 과제의 GLMsingle R²로 정의**된다. 5명 각각의 R2mean provenance에 33개 세션이 있고 주 분석 30개 모두 test trial을 포함한다. 30개로 제한해도 기존 축의 열 변화가 0이었다. | aggregate R²와 laiongeneral을 둘 다 독립 selector의 입력에서 제외한다. M은 역사적 양성 비교군. 보관 I∩M에서 Cluster−Random은 −.0845/−.1156, train-reliable subset에서 고정 OPA H3는 +.357이었다. 이는 동일 모델의 출력 평균 민감도다. 누출로 인한 인과적 과대평가의 부호나 크기는 여기서 결정할 수 없다. |
| 확인 · 높음 | 공식 배포는 TYPED(b4)만 제공한다. 개인·세션 내 HRF 선택, GLMdenoise noise pool과 PC, fractional ridge 및 trial 설계가 여러 run/trial을 함께 이용한다. 실제 model HDF5에 betasmd, HRFindex(run), R2(run), FRACvalue, pcregressors, pcvoxels, noisepool, rr/glmbadness가 있다. 같은 세션의 학습 beta가 holdout 측정과 통계적으로 독립이라는 보장은 없다. | 공개 beta는 모든 방법에 공통인 관측 타깃으로 명시한다. 보조 HDF5에서 열을 고르거나 test행을 지우는 것으로 원래 GLM 적합을 되돌릴 수 없다. sub-01/ses-01 summary는 12 run, 1,044 trial, 769 condition, wantlibrary·wantglmdenoise·wantfracridge=1, TYPE D만 출력한다. 다른 참가자의 모든 옵션이 같다고 확대하지 않았다. 효과의 방향·크기는 미측정이다. strict 방법은 아래 별도 설계를 따른다. |
| 확인 · 중간~높음 | `train_one`은 각 epoch 뒤에 true test loader를 평가해 지표를 로그에 쓴다. epoch 100이 고정이고 저장된 validation split은 선택에 사용하지 않았다는 기록이 있다. test에 역전파했다는 증거는 없다. 하지만 연구자가 튜닝·개발 중 결과를 볼 통로가 있다. | 새 trainer API에 `fit(train, validation=None)`만 전달하고 test 평가를 별도 실행으로 분리한다. epoch 100 고정 시 중간 점검은 손실/훈련 내부 validation만 사용한다. 여러 threshold, epoch, seed, γ, 후보 pool 중 test가 유리한 값을 고르지 않는다. 과거 이미 검토한 test에 대한 후속 결과의 성격을 표시한다. |
| 처리 · 정렬 | run 내부 beta_index와 세션 volume index의 혼동, 서로 다른 R²·anatomical·HDF5 축, C/F 순서, hyphen 유무가 위험했다. 실제 ID·차원과 새 grid 좌표를 확인했다. `opa_repeats.py`는 R²/HRF 좌표와 원 beta를 대조하지만 지원 밖을 0으로 초기화한다. | 새 경로에서는 축을 `subject, affine, ordered flat indices, loader`로 잠근다. 비관측·미적합을 생리학적 0과 구분해 validity를 별도 보존한다. beta-header로 geometry를 읽을 수 있지만 test 신호로 지원 영역을 정하지 않는다. 다른 참가자 column index 재사용 금지. |
| 처리/잔여 · split | 동일 image ID의 모든 반복은 한쪽에 속하고 학습에서만 세션별 평균·표준편차를 낸 뒤 영상별로 평균낸다. 한편 held-out stimuli의 영상 특징으로 정의한 공식 Cluster/Tau 분포와 frozen encoder의 대규모 사전학습 이력은 각각 설계된 분포와 사전 노출의 문제다. | 공식 benchmark는 발표된 split으로 유지하고, 픽셀 중복/근접 복제 및 사전학습 노출 가능성을 따로 보고한다. ROI·모델 변형 결정에서 held-out beta와 지표를 격리한다. 피험자 간 pooled 모델은 해당 subject별 split을 섞지 말고 동일 이미지가 경계를 넘지 않는 pooled split을 사용한다. |
| 잔여 · 정규화/캐시 | session z-score는 outer train만 사용하지만 inner validation을 떼기 전에 만든 outer z-score·신뢰도 mask를 그대로 쓰면 inner 선택에 validation이 참여한다. 작은 표준편차에 epsilon을 더하는 기존 처리와 finite 요약은 퇴화 voxel을 숨길 수 있다. 기존 NPZ 이름만으로 방법·mask·버전을 구분할 수 없다. | 각 inner FIT에서만 mean/std, feature 전처리, reliability, cluster 등 학습 객체를 산출한다. 학습 분산·유한 반복 개수에 기반해 제외 규칙을 고정하고 test 실패는 결측 분모로 보고한다. 최종 outer refit 한 번 후 test 평가. 새 cache 키에 participant·split ID 해시·ordered axis 해시·beta 버전·정규화·코드/프로토콜 해시 포함. 연구용 새 cache는 동결 NPZ와 분리한다. |
| 잔여 · 군집과 평가 | replication checkpoint로 만든 OPA 군집을 모든 공식 fold에 적용하면 일부 held-out 이미지가 그 checkpoint의 학습에 쓰였다. 제안된 분할별 재적합과 고정-군집 분석은 질문이 다르다. 자연은 측정 beta, 생성은 guide 예측으로 순위를 매기고 자연 비교 pool에는 학습 영상도 있다. CoCa와 guide 모두 대규모 시각·언어 사전학습을 공유한다. | 각 학습 fold에서만 vMF를 재적합한다. 두 성분, 공통 κ=64, seed 0의 32개 초기화, 최대 200 EM, 우도 선택·RAS y 이름을 고정한다. 양 hemisphere 안정성·label-invariant ARI·Dice·빈 군집을 모두 보고한다. guide의 자기순위와 별도로 독립 evaluator·held-out-only natural retrieval·같은 seed 무가이드 대조를 둔다. 이들로 사람의 지각이나 생성물의 뇌 반응을 단정할 수 없다. |

공식 ROI와 GLMsingle의 정의, 보관 voxel 감사, 정렬 코드가 근거다. [ROI 정의](https://laion-fmri.hebartlab.com/rois.html) · [GLMsingle 배포 사양](https://laion-fmri.hebartlab.com/glmsingle_betas.html) · [기존 voxel 감사](/engram/nklab/mb4882/BrainDiVE_re_vision/references/voxel_selection_audit/README.md) · [세션 정렬 코드](/engram/nklab/mb4882/BrainDiVE_re_vision/laion_pipeline/indexing.py)

**이름이 다른 동일 자극도 검사했다.** 25,052개의 원본을 Loader의 표시 방식으로 디코딩해 가로·세로·전체 RGB 픽셀의 SHA-256을 비교했다. 서로 다른 이름을 가진 동일 픽셀 쌍이 5개 있어 고유 표시 영상은 25,047개다. 65개 참가자별 보관 split 전부에서 이 쌍이 outer train과 test를 가로지른 경우는 0건이었다. 새 inner validation에서는 이 가족을 함께 배정한다. 크롭, 리사이즈, 유사 프레임 등 근접 복제는 이 검사 범위 밖이다. [동일 픽셀의 이미지 이름](/share/nklab/users/mb4882/braindive_axon/exact-image-groups.tsv) · [65개 split별 교차 검사](/share/nklab/users/mb4882/braindive_axon/exact-image-crossings.tsv)

### 선택 방법과 주장할 수 있는 범위

1. **주 분석 후보 I.** 개인별 전체 독립 fLoc 합집합을 학습의 출력 축으로 사용한다. 원래 broad category 및 FFA1∪FFA2, OFA, OPA의 parcel·contrast·명목 threshold·retinotopic EVC 배제를 유지한다. 원 연구의 ‘전체 higher-visual cortex’ 평균과 새 ‘네 범주의 fLoc 합집합’ 평균은 대상 모집단이 다르므로 각각 표시한다. 공통 I∩M에서는 같은 이미지와 voxel로 직접 비교한다. 표준공간의 단순 해부학 atlas로 바꾸거나 R² 기준만 제거하는 방법은 이 목표를 만족시키지 못한다.
2. **보조 S.** 같은 독립 후보 I 위에서 각 outer FIT에 속한 영상 반복만 시간순 홀짝으로 나누고 영상별 두 평균 사이 voxel별 Pearson r을 구한다. 과거에 명시한 최소 30개 유한 쌍, r≥.20, 세션 FIT std>10⁻⁶를 고정한다. 이 조건의 I∩S는 65개 fold에서 1,742–3,037 voxel이다. 양쪽 모두에서 같은 test ID·평가 함수를 쓰고 coverage와 성능을 나란히 낸다. 단지 I에서 학습한 예측을 subset으로 집계하는 분석에는 두 번째 학습이 필요하지 않다. **S 전용으로 학습한 encoder/guide**를 주장할 때만 별도 적합한다. 전체 higher-visual 영역의 순수 train-only 선택을 묻는다면 image-task R²에 의존하지 않는 개인 cortical ribbon·retinotopic/anatomical atlas를 후보로 먼저 잠그고 S를 적용해야 한다. 현재 I로 검증한 범위를 그 전체 피질에 확대 해석하지 않는다.
3. **반복과 split 내 독립성.** 홀짝 반복은 같은 세션 잡음을 공유할 수 있다. train 내부의 run/세션을 나눈 독립 halves, 반복수·촬영 간격·ROI 크기별 민감도를 함께 정한다. 같은 image ID와 확인한 중복 가족은 각 학습/검증 경계에서 함께 취급한다. shuffle/negative control은 training labels만 바꾸며 실제 test 대응은 보존한다. 반복 trial을 독립 표본처럼 증식시키지 않는다.
4. **엄격한 upstream 대조.** 먼저 TYPED가 개인·세션별 독립 처리됐고 다른 세션에서 가져온 HRF, nuisance, scaling, mask가 없는지 producer 설정과 pin을 확인한다. 충족하면 acquisition 기준 세션 전체 holdout 및 중복 이미지 purge를 설계할 수 있다. 학습을 완료한 뒤 평가 세션만 열고, 새 세션의 척도는 학습에서 고정한 변환 또는 별도의 사전 지정 calibration run으로 처리한다. test 세션을 통째로 z-score해 학습 척도를 만들지 않는다. 이 실험은 공식 이미지 split과 다른 질문이다. **공식 image split을 유지한 원시 BOLD 독립성**이 주장이면 preprocessed tedana time series, event/design/timing, confounds, 공간 mask·좌표계, 처리 코드·옵션을 별도로 확보하고 run/time 블록을 분리한다. HRF·noise pool·PC 차수·ridge fraction은 FIT에서만 추정하거나 별도 calibration에서 고정하고, held-out 획득 블록에 고정 절차를 적용한다. 겹치는 HRF와 시간 인접 이벤트의 guard interval도 정한다. 우선 1명, 1개 acquisition 대조로 공식 TYPED 결과와 비교한 후 규모를 결정한다. 지금 808개만으로 이 재적합을 완료할 수는 없다.
5. **사전 동결과 반증 시험.** primary·secondary estimand, participant/fold 가중치, 미충족 cell 처리, multiplicity family, seed/pool 크기와 실패/재시도 규칙을 실행 전에 기록한다. train 프로세스에서 test 결과를 읽을 수 없게 하고, fixture의 test beta 값과 순서를 바꿨을 때 FIT 통계·선택 voxel·checkpoint 선택·군집 assignment가 동일한지 검사한다. upstream은 raw holdout을 바꾸어 훈련 산출물이 동일한지 별도로 시험한다. 이미 관찰한 OOD H3의 새 분류 규칙은 탐색적이다. 완전히 새로운 확증에는 잠가 둔 별도 acquisition 또는 외부 표본이 필요하다.

## 5. 새 labels와 embeddings의 실제 활용 범위

v0.3.0 label 파일은 194,252행, 고유 stimulus 25,052개, dictionary 2,986항목이다. `image_name, label_idx`는 중복이 없고 모든 label이 dictionary에 연결됐다. LAION 21,871, NSD 240, THINGS 720, THINGSplus 1,850, OOD 371개 영상 전체가 적어도 한 행을 가진다. label 출처별 행 수는 model 124,695, human 46,712, filler 21,364, author 1,130, recovered 351이다. **후보 단어의 출처, 사람이 클릭했는지, 그 속성이 화면에 실제로 없었는지는 다른 정보다.** 사전이 정의한 클릭·미클릭, good/bad rater, 분모와 반올림을 보존한다. 집계된 표에서 개인별 rater identity나 inter-rater κ를 복원할 수 있다고 가정하지 않는다.

기존 caption 사전의 단어를 다르게 고르지 않고, label 문자열 정확 일치와 good rater 유효 투표 ≥3, 그중 클릭 ≥75%라는 **새로운 탐색적 규칙**으로 신경 반응을 열기 전에 지원을 셌다. 표는 양쪽 cue를 동시에 충족한 영상을 제외한 고유 이미지 수다. 이번 규칙에서 아래 각 쌍의 양쪽 동시 충족은 0장이었다.

| 자극 | H1 face / place | H2 face / shape | H3 indoor / outdoor-nature |
|---|---:|---:|---:|
| OOD 371 | 3 / 14 | 3 / 0 | 6 / 6 |
| shared LAION 641 | 26 / 39 | 26 / 0 | 0 / 5 |

OOD H3의 6/6은 이전 caption 정의의 11/12를 대체할 근거가 아니다. 얼굴·형태가 대칭적으로 라벨링되지 않고 실내/자연 cue도 데이터 소스에 따라 크게 달라진다. 다음 분석은 원래 caption과의 일치/불일치, rater denominator 및 coverage, 사전 동결한 단어군에 따른 효과 재측정, semantic cluster별 구성 차이, natural candidate의 CoCa 오류 기술이다. 독립적인 enclosure × natural/built, distance × geometry 셀이나 생성 이미지의 photorealism이 필요하면 해당 속성의 별도 맹검 annotation을 수집한다. 음식 label은 자극 속성 분석에는 유용하지만 food-selective neural ROI를 정의하지 못한다.

구·교정 embedding 네 쌍의 **전체 행을 직접 비교**했다. 각 파일의 같은 OOD 116개 영상만 값이 달랐고 나머지 24,936개는 동일했다. master image 순서와 valid flag가 일치했다. CLIP ViT-H/14·DINOv2·PEcore는 1,024차원, SigLIP2는 1,152차원이다. 발표된 차이는 투명 이미지의 중간 회색 배경 합성과 일치한다. 공식 regular split이나 기존 epoch-100 readout을 이 수정 때문에 다시 만들 이유는 없다. OOD embedding을 직접 사용하는 거리·retrieval만 해당 버전으로 다시 산출한다. **연구 encoder는 별도 512차원 ViT-B/16**이며 기존 훈련에 밝기·이동·잡음 augmentation이 있다. 정적 배포 embedding으로 대체하거나 모든 train 특징을 한 번만 계산하면 원 학습 목표가 바뀐다. 평가 시 고정 RGB와 정확한 B/16 체크포인트의 불변 특징은 preprocessing·weight 해시가 일치할 때 재사용할 수 있다. [공식 업데이트](https://laion-fmri.hebartlab.com/release-history.html) · [실제 자극 비교 결과](/share/nklab/users/mb4882/braindive_axon/logs/stimuli.json)

## 6. 재실험 순서와 자원 예산

아래 시간은 대기열을 제외한다. 4090 시절 60개 generalization `train.log`의 첫/마지막 타임스탬프 차는 13.9–17.9분, 중앙값 15.5분이었다. sub-01 replication은 14.9분이었다. 데이터 생성, I/O, QC 또는 Axon 기종의 차이는 포함되지 않을 수 있다. 대규모 generation의 비교 기준은 기존 20,750개 계획 당시의 54.11 GPU-hour 추정치다. Axon 실측 및 승인된 자원 한도에 맞춰 첫 고정 pilot 뒤 예산을 갱신한다. [역사적 generation 예산](/engram/nklab/mb4882/BrainDiVE_re_vision/references/generation_audit/preflight.md)

| 순서 | 산출물·선행 조건·완료 판정 | 작업량과 자원 |
|---|---|---|
| 0 · 완료 | 두 view, 808개 Manifest, 기존 공유 archive, 5개 독립 축, 65개 split 및 보관된 train-repeat 선택의 대응. 실데이터 smoke와 동결 통계 replay. | CPU, GPU 0 |
| 1 · 먼저 | 방법 결정문을 버전으로 고정한다. I를 주 분석, I∩S를 보조로 할지, strict acquisition 대조까지 할지 결정한다. 결과표 빈 양식·seed·누출 불변성 검사·split별 자극 분모를 먼저 고정한다. checkpoint·normalizer·cluster·labels의 출처 필드를 결정한다. 별도로 모델 파일·라이브러리를 복원해 training 이미지 한 장에서 원래 encoder/readout을 통과시킨다. | 0.5–1 연구일, CPU 우선. 이후 Slurm GPU 1개에서 forward만 약 5–10분 예약 |
| 2 · 입력 구현 | 현재 제공한 독립 축으로 full-I session extractor를 새 trainer에 연결한다. 현재 `laion_pipeline.train/generalize`는 **역사적 M 방법**이다. 세션당 순차 1회 읽기 또는 검증한 HDF row map으로 유효 support와 trial 순서 보존. train-only transform/validation 분리와 test 값에 대한 불변성 테스트. `(hash of dataset, IDs, support, preprocessing, code)`로 신규 cache를 키잉한다. | 1–2 연구일. CPU 2–4개, session 단위 streaming, 8–16 GiB부터 실측. 5명 I의 전체 trial×voxel float32 값은 약 3.0 GB로, 65벌 복제할 필요가 없다. |
| 3 · 필수 encoder | 프로토콜 승인 후 sub-01 replication과 사전 지정 Cluster fold 한 개를 smoke로 삼는다. 성능의 방향이 아니라 배치 정렬·MSE·재시작·결측 처리·자원으로 합격 판정한다. **최종 5 replication + 60 generalization = 65 모델**. 동일 조건을 만족한 pilot은 65개에 포함한다. 검증·모델 선택은 FIT 내부에서만 한다. | 한 번에 Slurm GPU 1개/작업. 4090 로그 단순 환산 약 17 GPU-h, CPU 공급·깊은 검증 포함 17–30 GPU-h 계획. 학습 가능 VRAM·batch 64는 pilot에서 기록 |
| 4 · 필수 수치 분석 | Random 5, Tau 1, Cluster 5, OOD 1의 개인별 metric·CI·coverage. M, I, I∩M, I∩S를 같은 열/이미지에서 비교한다. OPA는 각 fold weight에서 vMF를 다시 맞추고, 반복·threshold 순서·pRF 품질/피복을 계산한다. OOD 부차 분석을 원래 제안의 우선순위와 구분한다. | CPU 0.5–2일, 필요 시 inference만 소량 GPU. 선정된 S만으로 별도 학습한 guide가 필요하면 최대 65 fits 추가. I 위에서의 기존 예측 subset 비교는 추가 0 fits |
| 5 · 필수 generation 범위 결정 | Finding 1 replication은 수정된 5개 guide로 4개 독립 범주, 원논문 명목 γ=130·동일 seed/pool/분모. 제안서의 Generalization은 **5명 × (Tau 1 + Cluster 5) = 30 guide**, 각각 4개 범주. 같은 예산의 Random 비교가 필요하면 그 조건도 효과를 보기 전에 지정한다. 모델별 holdout natural baseline, 무가이드·타인 evaluator, tie·missing-seed 규칙 포함. | 1,000개/범주면 replication 20,000장 약 52 GPU-h, Tau+Cluster 120,000장 약 313 GPU-h. 100개/범주만 사전 지정하면 각각 약 5/31 GPU-h이지만 tail 정밀도와 원논문 비교 범위가 바뀐다. 크기는 결과 확인 전 선택. 모든 fold × 모든 γ 조합 생성은 요청하지 않음 |
| 6 · Human 및 후속 | FFA/OFA의 realistic human face·animal·abstract, OPA의 indoor·geometric·natural·distant에 대해 target/seed/participant를 가리고 좌우·순서를 균형화한다. 관찰자는 독립 recruit, same 선택지 허용, 탈락·동률·불확실·패널 셈법 고정, observer와 fMRI participant·image panel의 반복을 모델링한다. Columbia의 연구 심의 판정과 natural stimulus 표시 권한을 먼저 확보한다. 새 guide에 대한 결론이면 그 guide의 패널을 사용한다. | 설계·파일럿 약 1–2주 + 외부 심의·모집. 보관안 7×10명×75판단 = 5,250판단, 49.6–71.5 유급 인시. 실제 평정 자체 GPU 0. 생성 이미지의 실제 뇌 반응은 별도 fMRI 실험 |
| 7 · strict GLM 및 확장 | 세션 독립 처리 근거와 데이터 가용성을 확인한 뒤 별도 estimand로 등록. 원시/tedana 재적합이 필요하면 한 사람 proof에서 효과·처리시간·디스크를 측정한다. 원래 식품 ROI, gradient movie, NSD cluster homology는 각자 별도 localizer·분석·비교 자료를 요구한다. | 설정 및 1인 파일럿 2–5 연구일의 계획치. 전체 GLM 계산량·TB 요구량은 raw shape·run 수와 구현을 확인한 뒤 산정. GPU 승인 전 CPU부터 진행 |

**재사용의 경계.** 기존 이미지를 동결 guide의 Human Evaluation에 쓰는 것은 가능하다. 독립 guide를 평가하는 실험에서는 자연 이미지 원본, 분류 prompt, 사전 고정 seed와 기록 형식, 검증된 fLoc/pRF 파일, 구현의 단위 테스트를 재사용한다. 예측, 생성물, vMF 결과, H3 및 새 guide의 이미지 순위는 그 guide에 맞춰 산출한다. 모델을 바꿔 생성한 결과로 과거 PNG를 재명명하면 안 된다. 백업 NPZ는 M 기준 역사적 비교용이다. OPA category·rank를 정의한 뒤 같은 이미지로 다시 독립적 발견이라고 보고하지 않는다.

### GPU 전환에 실제로 남은 조건

도구에서 Slurm controller의 `slurm` DNS와 Axon proxy의 이름을 해석하지 못했고 NVIDIA device node가 보이지 않았다. 실제 Axon의 Slurm 고장이나 CUDA driver incompatibility를 확인한 것이 아니다. 이 환경에서 CPU용 Torch·Torchvision은 서로 맞는 CUDA 12.1 빌드로 import됐다. `sinfo`, driver, 메모리, 실측 속도는 compute node에서 확인해야 한다. 새 queue 사본은 Slurm 할당의 `CUDA_VISIBLE_DEVICES`를 보존한다. 과거 `table1_generation.py`의 `/venv/braindive`, 소스 해시, worker/device 검사는 당시 실행의 동결 조건이다. 새 연구는 별도 protocol/worker manifest를 만들어야 한다. 역사적 guard를 삭제해서 재사용하지 않는다.

지정된 연구·공용 HF cache에서 정확한 B/16 snapshot을 찾지 못했다. encoder 측 `timm`, `safetensors`, generation 측 `open_clip`, `diffusers`, `accelerate`도 준비가 필요하다. 마운트된 모든 연구실 사용자 개인 디렉터리를 조사하지 않았다. encoder weight는 `timm/vit_base_patch16_clip_224.laion2b@fbadfdd1c0e903c58855b70ae04740b22da9d305`의 SHA-256 `35fcf20089626ce1534aa3d4d8d97a02ca79e171a1735d0c8d58e150eded9ad5`다. CoCa·SD2.1·B/16의 파일 단위 기준은 기존 `model_inputs.sha256`에 보존돼 있다. archive에 기록된 community SD weight와 원저자 weight의 비트 동등성은 검증되지 않았다. GitHub 릴리스는 guidance 크기에 영향을 주는 과거 구현 차이를 공지하므로 논문 명목 γ만으로 같다고 단정하지 않는다. [원저자 구현](https://github.com/aluo-x/BrainDiVE) · [모델 해시 기준](/engram/nklab/mb4882/BrainDiVE_re_vision/references/generation_audit/model_inputs.sha256)

아래는 **Axon 터미널에서 encoder 한 장을 CPU로 확인하는 복구 경로**다. 원래 패키지/weight cache 위치가 확인되면 우선 그 사본을 사용한다. `encoder-requirements.txt`의 timm은 역사적 기록 1.0.31이며, Hub·safetensors·fsspec은 현재 CPU 런타임용 호환 후보 핀이다. GPU generation 환경 잠금 파일은 아니다. 개인 `encoder-packages` 아래에만 추가되며 Table 1의 대형 모델을 받지 않는다. 기존 패키지가 이미 해당 경로에서 검증됐다면 설치 명령은 생략한다.

```bash
cd /share/nklab/users/mb4882/braindive_axon
./axon-python -m pip install --only-binary=:all: --no-deps \
  --target "$PWD/encoder-packages" -r "$PWD/encoder-requirements.txt"
# 다른 백업 HF hub가 있으면 BRAINDIVE_EXISTING_HUB에 해당 경로를 지정한다.
./prepare-encoder
HF_HUB_CACHE="$PWD/model-cache/hub" ./axon-python "$PWD/model_preflight.py"
# CPU forward 통과 및 Slurm 자원 정책 확인 후, GPU 한 장에서 forward만 확인
sbatch --export=ALL,HF_HUB_CACHE="$PWD/model-cache/hub" \
  --output="$PWD/logs/gpu-%j.log" "$PWD/gpu-probe.sbatch"
```

`prepare-encoder`는 기존 정확한 weight가 있으면 SHA를 검사한 뒤 링크하고, 없을 때만 해당 revision의 단일 weight를 개인 경로에 받는다. `model_preflight.py`는 오프라인 hash, HF ref와 timm 버전, 실제 training 이미지 한 장, 원 checkpoint의 strict state load 및 (1, 9248) 유한 출력을 요구한다. 아직 이 forward의 성공이나 GPU 학습 준비 완료를 보고할 수 없다. `--phase generation`은 파일·패키지 존재 확인용이다. 실제 Diffusers/CoCa의 동등성은 이후 고정 fixture, scheduler, latent, FP16, 생성 trace로 검사한다.

**우선순위 결정.** 지금 착수할 일은 독립 I/조건부 TYPED에 대한 프로토콜 동결과 새 trainer의 FIT/test 분리다. 이어서 단일 encoder forward, 제한된 학습 파일럿, 65개 encoder 검증을 마친다. 그 뒤 Tau·Cluster의 split별 생성과 관찰자 연구에 얼마의 예산을 쓸지 결정한다. 인간 판단·Food·원시 GLM 독립성처럼 다른 자료가 필요한 결론은 별도 상태로 유지한다.

## 검토 범위와 재실행 근거

* **데이터와 학습** — `indexing, masks, preprocess, dataset, train, generalize, generalization_queue, metrics`. import되는 파일, split 정의, 정렬·정규화·control·모델 선택의 경계를 검사했다. 물리 입력과 새 업무용 경로의 실제 읽기 검증을 함께 남겼다. [코드 41개 파일의 기준·작업 사본 해시](/share/nklab/users/mb4882/braindive_axon/source-inventory.tsv) · [실데이터 smoke](/share/nklab/users/mb4882/braindive_axon/logs/smoke-conda.json) · [16개 테스트 결과](/share/nklab/users/mb4882/braindive_axon/logs/tests.log)
* **ROI·군집·생성·평가** — `rois, roi_generalization, opa_methods, opa_repeats, opa_threshold, opa_retinotopy`, FFA/OFA·transfer·guidance 계열, `replication*`과 `table1_*`의 결과를 해당 protocol, 결과 CSV, 체크포인트, 이미지 키에 연결했다. 65개 모델은 로드 가능한 state와 shape를 확인했다. 22,000개 이미지의 재생성이나 전량 중복 해싱은 하지 않았다. [연구 범위별 기존 감사](/engram/nklab/mb4882/BrainDiVE_re_vision/references/submission_audit/README.md) · [CPU 재생](/share/nklab/users/mb4882/braindive_axon/logs/replay.log) · [생성 키와 HDF5 대조](/share/nklab/users/mb4882/braindive_axon/logs/archive-check.json)
* **덮어쓰기 없는 재사용** — 두 프로필이 같은 데이터 payload를 참조하며 새로운 실험은 고유 output 경로를 써야 한다. 보관된 진단 스크립트에는 절대 경로와 소스·결과 동시 배치를 전제하는 항목이 있다. 모든 과거 CLI를 그대로 새 확증 실험의 launcher로 승인한 것은 아니다. 공식 loader는 이 작업에서 필요한 read API를 확인했다. 서브프로세스 S3 downloader·template-space·면 표면 투영·확산 생성까지 검증한 환경은 아니다. [활성 입력 카탈로그](/share/nklab/users/mb4882/braindive_axon/catalog.tsv) · [공유 원본 전체](/share/nklab/users/mb4882/braindive_axon/shared-archive.tsv) · [65개 split·독립 축](/share/nklab/users/mb4882/braindive_axon/splits-and-axes.tsv) · [고정 outer fold의 S∩I 재사용표](/share/nklab/users/mb4882/braindive_axon/outer-repeat-selection.tsv) · [CPU 환경](/share/nklab/users/mb4882/braindive_axon/logs/environment.json)
