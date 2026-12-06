# BrainDiVE A40 벤치마크 · 연구 재개 상태

2026-12-05 Axon. 현재 제약은 Codex 셸에서 외부 프록시와 Slurm controller의 이름을 해석할 수 없고 GPU driver에 연결할 수 없다는 점이다. 모델 복구와 패키지 설치를 실제로 시도했다. 벤치마크 Job ID와 A40 측정값은 아직 없다. [현재 사전 점검 로그](logs/a40-current-preflight.log)

기존 Engram 데이터, 원 연구 코드, readout과 생성물은 보관본에서 읽고 새 실행 코드는 개인 작업 사본에 두었다.

## 1. 모델과 실행 환경

기존 SHA-256 Manifest에는 벤치마크에 필요한 입력이 13개 있다. **가중치 4개와 설정·토크나이저 9개**다. 설정 7개는 고정된 SD 2.1 revision에서 복원해 원래 바이트의 SHA-256과 일치시켰다. 어휘표와 merges 2개는 이미 공용 HF cache에 동일한 SHA-256이 있어 링크했다. 개인 cache에서 9개를 확인했다. 아래 4개는 저장된 바이너리와 대조할 수 없었다. [개별 파일의 기대·관측 SHA와 실제 위치](model-cache/benchmark-models.json) · [기준 Manifest](/engram/nklab/mb4882/BrainDiVE_re_vision/references/generation_audit/model_inputs.sha256) · [SD 고정 revision](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955)

| 저장소 | 아직 필요한 상대 경로 |
|---|---|
| SD 2.1 base | `text_encoder/model.safetensors` |
| SD 2.1 base | `unet/diffusion_pytorch_model.safetensors` |
| SD 2.1 base | `vae/diffusion_pytorch_model.safetensors` |
| timm ViT-B/16 LAION-2B | `model.safetensors`, revision `fbadfdd1c0e903c58855b70ae04740b22da9d305` |

설치된 Python 3.11.13, Torch 2.4.1+cu121, torchvision 0.19.1+cu121을 기반으로 삼았다. 준비 명령은 timm 1.0.31 및 고정한 Diffusers·Transformers 등 8개 패키지를 개인 디렉터리에 설치하고 원 SAG class를 실제로 import한 후 환경을 게시한다. wheel 선택·해시를 pip 보고서에 기록한다. 기존 GPU Python이 있으면 `BRAINDIVE_GPU_PYTHON`으로 지정할 수 있다. 이 구성과 이전 Python 3.12/Torch 2.15 환경 간 수치 동등성은 GPU에서 판정해야 한다. CoCa는 생성·학습 시간 측정에 쓰이지 않지만 후속 분류·의미 평가에 필요하다. [패키지 목록](perf/gpu-requirements.txt) · [환경 점검](perf/check_env.py) · [실제 설치 오류](logs/gpu-env-restore.log) · [timm 릴리스](https://pypi.org/project/timm/1.0.31/)

## 2. 실제 Axon 터미널 실행

```bash
cd /share/nklab/users/mb4882/braindive_axon
./perf/ready-benchmark
```

이 명령은 현재 환경 설치·검사, 누락 모델의 고정 revision 복구, 13개 SHA-256 대조, 기존 guidance import 테스트, 데이터·checkpoint·seed 사전 점검을 순서대로 수행하고 벤치마크 한 건을 제출한다. 이미 받은 동일 바이트는 재사용하며 네트워크를 사용하는 단계는 로그인 노드에서 끝낸다. 기존 완성 cache를 추가 검색할 때는 명령 앞에 `HF_HUB_CACHE=/실제/hub`를 지정할 수 있다. 외부 인덱스 대신 개인 wheel 저장소를 쓸 때는 pip의 `PIP_NO_INDEX=1` 및 `PIP_FIND_LINKS=/실제/wheelhouse`를 사용할 수 있다.

기본 Slurm 설정은 `burst`, `nklab`, 단일 노드 A40 3장, CPU 6개, 메모리 56 GiB, 시간 상한 3시간이다. 출력의 job ID로 `squeue -j JOB_ID`와 `sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode`를 조회한다. GPU 노드의 실제 GRES 명칭이 다르면 `./perf/ready-benchmark --partition=... --gres=...:3`으로 제출 옵션을 전달한다. 세 개의 서로 다른 실제 A40 UUID가 필요하다. [Slurm 파일](perf/a40.sbatch) · [제출 전 검사](perf/submit)

배치 상한 기본값은 16이다. 32까지 시험할 때는 위 명령 **대신** `BRAINDIVE_MAX_BATCH=32 ./perf/ready-benchmark` 한 번을 실행한다. B=1·2·4·8·16·32의 실제 50-step trial에서 이전 peak와 잔여 VRAM을 보고 다음 크기를 결정한다. 10% 또는 2 GiB 중 큰 여유분을 남기는 추정과 실제 OOM 검사를 사용한다. 세 장 공통 지원 크기를 정하고, 이 크기 이상으로 동일 seed 수를 잡아 큰 batch도 실제로 채운다. 각 후보에서 워커 간 barrier로 생성과 PNG/trace 기록의 동시 경과 시간을 측정한다. 워커당 seed 수는 최소 4, 최대 상한값이며 작업은 face와 text에서 반복한다. 새로 생기는 출력은 벤치마크 전용이다.

결과는 `logs/a40-<JOB_ID>.<고유문자>/summary.json`에 기록한다. 워커별 board VRAM·utilization은 1초 표본, allocator peak는 CUDA 측정값이다. serial과 동일한 latent·픽셀, step response와 delta norm의 허용오차(절대 10⁻⁵, 상대 10⁻⁴), 실제 FIT 이미지의 ROI gradient를 검사한다. gradient 기준은 유한하고 0이 아닌 기준 gradient, cosine ≥ 0.9999, 상대 L2 ≤ 0.005, ROI response 절대 오차 ≤ 0.0001이다. 모든 GPU에서 통과하고 face·text 두 구간 모두 빨라야 최적화 후보가 된다. 옛 RTX 4090 PNG·trace와 새 serial의 일치 여부도 별도 기록한다. 새 readout의 epoch 100과 4개 ROI로 확인해야 연구용 대량 생성에 적용할 수 있다. [벤치마크](perf/benchmark.py) · [gradient 검사](perf/roi_probe.py) · [집계](perf/telemetry.py)

## 3. 독립 voxel과 새 학습 경로

독립 4BarScreenfLoc 범주 contrast의 z>2, 해당 parcel 및 EVC 제외로 미리 고정한 참가자별 전체 축을 사용한다. 폭은 sub-01 4,500, sub-03 5,723, sub-05 3,935, sub-06 4,386, sub-07 5,332다. 각 축에 face·scene·body·text의 readout 열을 다시 매핑하고 각 입력 mask·statmap과 축의 SHA를 기록했다. 5명 모두 네 ROI 합집합이 해당 독립 축과 정확히 같았다. ROI 사이 겹침을 허용한다. [ROI별 수치](logs/full-floc-guide-columns.log) · [실제 열·원본 SHA](outputs/full-floc-v1/guides)

세션 캐시는 공식 trial 순서와 metadata의 image ID, NIfTI grid, HDF5의 R2·HRF 행 순서를 검증하여 GLMsingle TYPE D의 전체 독립 축만 추출한다. 모든 split이 같은 세션 소스를 참조한다. 이미지 과제 R2·HRF는 공개 HDF의 행 좌표 복원에만 필요하다. 세션의 미측정 값은 결측으로 둔다. FIT에서는 등록한 이미지 ID의 행만 사용하여 세션별 정규화와 반복 평균을 수행한다. 유효하게 관측된 voxel에서 이미지별 MSE를 낸 뒤 이미지를 등가중한다. sub-01 replication 30세션의 실제 FIT 결과는 4,712 × 4,500, 유효 비율 100%였다. [FIT 입력](perf/independent_inputs.py) · [실제 전체 fold 구성](logs/full-floc-sub01-replication.log) · [등록된 split](splits-and-axes.tsv)

**전체 65개 outer split에 대한 실제 FIT 지원 점검을 마쳤다.** 5명 × 30세션의 추출 행렬 150개와 개별 SHA-256 receipt를 생성했다. 행렬 파일의 합은 3,042,394,624바이트다. 65/65에서 FIT 이미지별 반복수는 메타데이터와 일치했고, 반복을 합친 뒤 유효 관측이 없는 이미지나 voxel은 0개였다. 모든 FIT 이미지 × 독립 voxel 조합에 최소 한 번의 유효한 관측이 있었다. 이 검사는 각 개별 trial에서 모든 voxel이 항상 측정됐다는 의미까지 포함하지 않는다. [세션 SHA와 fold별 수치](logs/fold-coverage.jsonl)

sub-03 Cluster fold 0에서도 실제 FIT 전체 4,298 × 5,723의 정규화·반복 평균을 실행했고 유효 비율은 100%였다. [Generalization 실행 기록](logs/full-floc-sub03-cluster.log)

sub-01의 옛 축과 새 축에 공통인 3,620개 voxel을 실제 뇌 좌표로 대응시켰다. 같은 4,712장의 보관 train beta와 새 FIT 행렬에 대해 17,057,440개 값을 비교했다. 평균 절대차는 2.16×10⁻⁷, 최대 절대차는 3.10×10⁻⁶이었고 전체가 10⁻⁵ 이내였다. 새 축의 추가 voxel 또는 모델 예측에 대한 동등성은 이 대조에서 측정하지 않는다. [역사적 입력 대조 결과](logs/full-floc-historical-overlap.json)

새 trainer는 기존 비교 조건인 frozen B/16, 증강, batch 64, AdamW, 고정 epoch 100을 사용한다. Test 점수를 epoch마다 열던 호출을 제거하고 checkpoint·FIT normalizer·세션별 hash를 함께 저장한다. 별도의 평가 명령이 완성된 checksum을 대조하고 동결한 normalizer만 사용해 held-out prediction과 관측값을 기록한다. 평가 loader를 매 epoch 호출하지 않으므로 과거 PyTorch 실행과 동일한 RNG 소비 순서 또는 최종 가중치까지 같다고 가정하지 않는다. [학습 경로](perf/full_floc.py) · [분리된 평가 경로](perf/holdout.py)

**독립성의 경계.** 독립 fLoc 축과 downstream FIT-only 변환은 구현했다. 고정 outer split의 train-repeat S∩I는 기존 재사용표에 있으며 새 inner fold에서 쓸 train-only voxel 선택·튜닝은 별도다. 공개 TYPE D가 한 세션 내 train/test trial을 공동 추정했을 가능성 때문에 raw BOLD부터 완전한 독립을 입증한 상태는 아니다. 원시 GLM의 추정 범위 확인 또는 독립 run/session을 사용하는 별도 GLM 대비가 필요하다. 이 제한은 모델 성능이 좋거나 GPU가 빠르다는 이유로 해소되지 않는다. 기존 65개 readout은 기존 voxel 축 비교군이다. [Leakage 근거와 분석 선택지](RESEARCH_RESTART.md) · [train-repeat 재사용 근거](outer-repeat-selection.tsv)

## 4. A40 측정 후 시간 예산을 읽는 방법

생성 기본 분모는 replication 20,000장과 generalization 120,000장이다. 65개 readout, 100 epoch, 작업자가 맡은 각 split의 실제 FIT 이미지 수를 기준으로 계산한다. 학습 측정에는 새 독립 축과 masked loss를 사용한다. sub-01·03·05에서 128장의 실제 FIT 이미지로 배치 64를 두 번 업데이트하고, 동일 초기값에서 serial과 최적화의 loss·파라미터·evaluation feature를 비교한다. 임시 readout의 네 ROI gradient도 점검한다. 이 작은 업데이트는 연구 결과에 포함되지 않는다.

`fixture_winner`는 실제 같은 GPU의 serial과 통과한 후보 중 선택된다. `serial_history_equivalent`와 `training_pilot_roi_gradients_passed`를 함께 본다. `generation_static_wall_h`는 3장 합산 images/s와 가장 큰 worker 할당량(140셀 중 47셀)을 반영한다. `current_fit_plus_generation_wall_h`는 현재 trainer와 생성의 계산 시간 범위다. `current_fit_data_prep_and_generation_wall_h`에는 세션 캐시를 재사용하면서 fit마다 대상 구성 및 입력을 preload하는 시간 추정도 포함한다. 세 참가자의 서로 다른 voxel 축 폭·128장 timing을 남은 참가자와 전체 epoch로 외삽하는 추정이며 NFS 부하, 재시작, Slurm 대기, 최종 checkpoint 기록, CoCa와 인간평가에는 별도 예산이 필요하다. 초당 처리율의 역수나 4090 기록으로 A40 실측을 대신하지 않았다. [작업 할당](perf/work-plan.tsv) · [후보 풀 1,000장 유지 근거](A40_EXECUTION.md)

권장 순서는 13/13 모델과 실제 GPU 패키지 검증 → A40 3장 benchmark → 원본 serial·수치·ROI·시간 검토 → 독립 축 epoch-100 한 건과 평가/생성 검증 → 나머지 readout과 생성 순이다. 현재 제출 명령이 실행하는 범위는 벤치마크까지다.

## 실행 기록과 재현 명령

12개 테스트 모듈의 collection을 막던 상위 `open_clip` import를 실제 CoCa 채점 함수로 옮겼다. 분석 자료 165개를 개인 fixture에 연결하고 삭제된 과거 보고서 입력 10개를 tar의 역사적 SHA와 대조했다. 전체 기존 테스트 93개가 수집되고, 수집이 막혔던 43개가 통과했다. CPU 환경에서 실제 당시 readout class와 같은 소스임을 검사했고 OPA·sub-01·sub-03 경로는 실제 archive를 읽게 했다. 실제 ROI/epoch-100 readout과 단일 세션 NIfTI를 포함한 9개가 통과했다. [수집 목록](logs/legacy-test-collection.log) · [43개 결과](logs/recovered-tests.log) · [세션 및 ROI 결과](logs/legacy-roi-and-session-tests.log) · [추가 회귀 테스트](logs/readiness-regression.log)

보관 sub-01 loader로 원래 30개 NIfTI 세션을 다시 읽는 통합 테스트 2개도 16분 13초에 통과했다. 분할 수·반복수·beta 폭·readout 및 MSE를 실제 입력에서 확인했다. [전체 세션 테스트](logs/sub01-all-sessions-tests.log)

추가 CPU 회귀 테스트 15개가 통과했다. 여기에는 held-out 반응을 바꾸었을 때의 FIT 통계·gradient 불변성, 결측 처리, 이미지별 ROI gradient와 RGB 양자화, batch 용량 및 시간 예산 계산이 포함된다. 최대 B=32가 사용할 face/text 192건의 보관 record·PNG 경로와 50-step trace 길이도 확인했다. [확장된 기준 seed 검사](logs/expanded-benchmark-fixtures.log)

실제 Diffusers import 및 rclone immutable 백업 테스트는 개별 도구를 설치한 Axon에서 통과를 확인해야 한다. 기존 전체 suite와 해당 두 테스트를 지정해 재실행하는 명령은 각각 아래와 같다. rclone이 없으면 이 테스트용 실행기가 x86-64 Linux 공식 아카이브를 배포자 SHA-256과 대조해 개인 디렉터리에 설치한다. 벤치마크 제출에는 rclone이 필요하지 않다.

```bash
cd /share/nklab/users/mb4882/braindive_axon
./perf/legacy-tests -k 'original_pipeline_class_loads_with_current_packages or backup_copies_only_new_files_and_detects_damage'
# 전체 과거 suite를 별도로 재실행할 때
./perf/legacy-tests
```

후속 승인 뒤 단일 A40를 할당받은 셸에서 아래 순서로 첫 모델을 검증할 수 있다. 첫 줄의 fit은 100 epoch를 학습한다. 마지막 줄의 인자는 실제로 완료된 벤치마크의 디렉터리다. 동일 런타임·연구 코드·모델 SHA, guide ROI 열, 네 범주와 고정 seed를 사용하며 결과는 개인 검증 디렉터리에 기록한다. [새 readout 검증 명령 구현](perf/check_trained_guide.py)

```bash
cd /share/nklab/users/mb4882/braindive_axon
export HF_HUB_CACHE="$PWD/model-cache/hub"
./perf/python "$PWD/perf/full_floc.py" fit sub-01 replication
./perf/python "$PWD/perf/holdout.py" sub-01 replication
./perf/python "$PWD/perf/check_trained_guide.py" sub-01 replication "$BENCHMARK_RUN"
```
