# BrainDiVE · A40 세 장의 계산 예산과 실행 판정

**후속 기록.** 모델 복구, 확장 배치, 테스트, 새 독립 학습 경로와 현행 제출 명령은 [A40 준비 상태](A40_READINESS.md)에 갱신했다. 아래 수치와 기본값은 최초 검토 시점의 기록이다.

2026-12-05. 기준 연구 코드 `a9f208d`. 범주 선택성의 연구 단위는 참가자이고, 생성 수의 단위는 **참가자 × encoder split × ROI**다. 재현 실험은 20셀, 제안서의 Tau·Cluster 일반화는 120셀이다.

**권고안은 우선 생성 수와 50-step sampler를 고정하고, 세 GPU에서 서로 다른 seed 작업을 병렬 실행하는 것이다.** 3-way data parallel로 한 이미지를 나누는 통신이 필요 없다. 배치를 키워 절약할 수 있는 GPU시간은 아래 동등성 시험을 통과한 모드에서만 계산한다. 현재 A40 실측과 새 guide의 production 승인은 열려 있다. 원래 데이터, readout, PNG 및 결과는 건드리지 않았다.

## 실행 상태

| 항목 | 확인한 내용 |
|---|---|
| 보관 기준 속도 | 이번 벤치마크와 같은 sub-01, face/text, γ=130, seed 0–11의 RTX 4090 원본 24건에서 순수 sampling 시간 9.291–9.768초/장, 중앙값 9.424초/장, PyTorch 최대 allocated VRAM 6,752.9 MiB. PNG 기록, 모델 초기화, CoCa 평가는 시간에서 빠진다. 당시 GPU utilization 로그는 이 기록에 없다. [관측값](/share/nklab/users/mb4882/braindive_axon/logs/a40-historical-fixture.json) |
| A40 실제 속도·utilization·VRAM | **미측정.** 현재 세션의 `sinfo`는 controller `slurm`을 해석하지 못하고 `/dev/nvidia*`가 없으며 `nvidia-smi -L`도 driver와 통신하지 못했다. 별도로 지정된 공용 HF cache에서 벤치마크가 읽는 SD 2.1/B16 고정 파일 13개가 모두 누락됐다. Axon 자체에는 A40 탑재 노드들이 있다. 실제 job의 partition·GRES와 사용 자격은 Axon 터미널에서 확인한다. [로컬 preflight](/share/nklab/users/mb4882/braindive_axon/logs/a40-sandbox-preflight.log) · [Axon 노드 목록](https://columbiauniversity.atlassian.net/wiki/spaces/zmbbi/pages/85368111/Technical%2BSpecifications) |
| 코드 검증 | CPU에서 서로 다른 이미지의 gradient 독립성, seed 순서를 뒤집은 batch/singleton 응답·trace, cache의 순서와 반복 ID 처리, augmentation을 유지한 optimizer update, 분할 작업의 유일성과 전체 수, OOM·불일치 모드의 자동 제외를 시험했다. 이 fixture는 실제 diffusion 가중치의 수치 검증을 대체할 수 없다. 보관 코드 전체 pytest에서는 `open_clip`과 worktree에 없는 `references` 모듈 때문에 12개 모듈의 테스트 수집이 중단됐다. [최적화 테스트](/share/nklab/users/mb4882/braindive_axon/logs/a40-optimization-tests.log) · [전체 테스트의 환경 제약](/share/nklab/users/mb4882/braindive_axon/logs/a40-cpu-tests.log) |

실제 sub-01 FIT 32장으로 CPU 입력 비용도 측정했다. Engram에서 매번 읽고 표시·리사이즈·증강·hash까지 계산한 두 순회는 133.14초, 89.65초였다. resize 버퍼 18.38 MiB를 채우는 데 46.44초, 이후 같은 두 순회는 각각 0.046초였다. 두 augmentation seed 모두 전후 SHA-256이 같았고 서로 다른 seed의 출력은 달랐다. 시간에는 NFS 상태와 OS cache가 반영되어 있다. 기존 trainer도 개별 run 내 preload를 수행하므로 이 차이를 전체 학습 배속으로 환산하지 않는다. [CPU 입력 실측](/share/nklab/users/mb4882/braindive_axon/logs/a40-io.json) · [대상 테스트 21개](/share/nklab/users/mb4882/braindive_axon/logs/a40-targeted-tests.log)

## 구현 및 수치적 기준

- **Generation.** 기존 `make_brain_tweak`의 `reshape(-1)[indices]`는 B>1에서 첫 이미지 열만 선택한다. 새 경로는 예측을 [B,V]로 유지해 이미지별 ROI 평균을 구하고, 그 값들의 음의 **합**을 미분한다. 배치 전체 평균은 seed별 guidance를 1/B로 줄인다. 512×512, 50 steps, 빈 prompt, 원래 DPMSolver·SAG=.75·CFG=0·γ=130, CPU float32에서 seed별로 뽑아 fp16으로 바꾸는 latent 및 seed별 generator를 유지했다. 이미지별 50개 response와 nonzero finite delta norm을 GPU에 모아 마지막에 복사한다. 후보당 손실은 −response로 복원된다. [생성·학습 구현](/share/nklab/users/mb4882/braindive_axon/perf/optimize.py)
- **Precision과 모델 재사용.** 기존 생성은 SD/UNet/VAE fp16, image-to-guide·readout fp32다. 학습은 고정 ViT forward에서 원래의 CUDA autocast를 쓰고 readout, loss, AdamW는 fp32를 유지한다. 세 worker 각각 SD, ViT, readout을 한 번만 올린다. 기존 generation worker도 모델을 재사용했으므로 그 자체의 신규 speedup을 계산하지 않는다. 후보 경로는 빈 prompt의 embedding을 프로세스 내에서 재사용하며 higher-only에서 소비하지 않는 ViT key hook 2개를 생략한다. latent에 대한 gradient는 여전히 UNet, VAE, ViT를 통과한다. 별도 실험 모드에서만 guidance ViT를 BF16으로 비교한다. timestep 축소, 다른 scheduler, TF32 강제 전환, latent를 다른 ROI에 재활용하는 변경은 범위에 없다.
- **Encoding·입력.** 실제 학습 크기 64, MSE·AdamW·학습률·100 epoch·밝기·이동·픽셀 noise를 유지한다. 데이터 소스와 worker에 귀속된 바이트 한도 LRU가 이미지 이름으로 resize 결과를 여러 fold에서 재사용한다. 활성 dataset이 보유한 행 참조의 메모리도 별도로 예산에 넣는다. resize까지 CPU RAM에서 재사용하고 pin-memory와 비동기 전송을 비교한다. `fit_epoch`는 train loader만 받아 test의 매 epoch 평가를 없앨 수 있다. eval 전용 B/16 cache는 동일한 frozen model·stimulus reader에서 원래 순서와 중복을 복원한다. 25,052 × 512 float32이면 전체 벡터의 순수 용량은 약 49 MiB다. augmented 학습이나 매 step 달라지는 생성 이미지 guidance에 이 cache를 적용하지 않는다. 배포 CLIP-H embedding도 차원과 전처리가 다르다. 최종 생성물 채점에서는 원래 PNG 재개방·리사이즈 경로와 CoCa prompt·버전 규칙을 유지한다. 이미지·텍스트 특징을 재사용할 때는 해당 scorer와 preprocessing이 같아야 한다.
- **작업 분할.** 등록한 65 fit은 22/22/21, 140개 generation 셀은 47/47/46이다. 한 셀의 0–999 seed는 한 worker가 소유한다. 이미 완료한 정상 seed는 동일한 dataset/guide/ROI/worker protocol의 latent·PNG·trace·checkpoint 신원이 모두 맞을 때만 기존 no-overwrite publisher를 통해 재사용한다. 셀을 맡는 프로세스는 guide가 바뀔 때 readout만 교체할 수 있다. 새 연구용 trainer와 publisher에 독립 voxel 축·split·normalizer 신원을 연결하는 일은 production 시작 조건으로 남는다. 벤치마크는 매번 새 비공개 디렉터리에 쓰며 연구 결과에 합산하지 않는다. [65 fit과 140개 generation 셀](/share/nklab/users/mb4882/braindive_axon/perf/work-plan.tsv)

### A40 세 장으로 측정하는 방법

준비된 **실제 Axon의 GPU Python**이 있으면 `BRAINDIVE_GPU_PYTHON`으로 절대 경로를 지정할 수 있다. 기본값은 기존 `braindive` launcher다. 필요한 패키지는 PyTorch/torchvision, timm 1.0.31, safetensors, 호환되는 diffusers·transformers·accelerate, huggingface-hub 및 연구 Loader의 과학 패키지다. 과거 버전 목록·기준 모델은 보관본을 따른다. CPU 환경에서 이미 확인한 누락 패키지와 외부 모델은 별도 준비 대상이다. CoCa는 이 timing fixture에는 필요하지 않으며 최종 의미 평가에는 필요하다. [기존 패키지 기록](/engram/nklab/mb4882/BrainDiVE_re_vision/references/readiness/requirements-analysis.txt) · [모델 바이트 기준](/engram/nklab/mb4882/BrainDiVE_re_vision/references/generation_audit/model_inputs.sha256)

```bash
cd /share/nklab/users/mb4882/braindive_axon
sinfo -N -h -o '%N %P %G %f'
# 기존에 준비된 환경을 사용할 때만 두 변수에 실제 경로를 지정한다.
# export BRAINDIVE_GPU_PYTHON=/absolute/path/to/generation-env/bin/python
# export HF_HUB_CACHE=/absolute/path/to/verified/hub
./perf/submit
```

현재 읽힌 Axon의 `/etc/slurm/slurm.conf`에는 `nklab` 전용 노드에 A40가 없고, `burst`가 A40 노드와 `AllowAccounts=nklab`을 포함한다. 스크립트의 기본값은 `--partition=burst --account=nklab --gres=gpu:a40:3`이다. 실시간 노드 가용 여부는 터미널의 Slurm 출력으로 판단한다. 기본 자원 요청은 단일 노드 A40 3장, CPU 6개, 메모리 56 GiB, 최대 1시간이다. 해당 lab partition이나 실제 GRES 표기가 다르면 `./perf/submit --partition=… --gres=gpu:…:3`로 실제 등록값을 전달한다. 실행되는 프로세스가 세 장 모두의 이름과 서로 다른 물리 UUID를 검사한다. preflight가 모델 부족을 보고하고 사용할 cache가 없을 때는 다음 명령으로 개인 cache에 고정 파일만 복구할 수 있다. 기존 캐시가 일부 있으면 `--existing-cache /path/to/hub`를 추가한다.

```bash
./axon-python "$PWD/perf/prepare_models.py" --fetch-missing
export HF_HUB_CACHE="$PWD/model-cache/hub"
./perf/submit
```

제출 전 및 워커를 시작하기 전에 모델 SHA·revision, ROI와 readout, 데이터 경로, 1,000개 latent의 기준 SHA를 검사한다. 기존 1장 serial, hook·동기화를 줄인 1장, batch 2, batch 4, batch 2 + BF16 guide를 비교한다. 각 GPU가 같은 GPU에서 만든 serial 결과와 자기 seed를 비교한다. 모드별 warm-up을 제외하고 세 장을 barrier로 맞춘 뒤 각 모드의 두 구간에서 **생성 + PNG/trace 저장**의 makespan을 잰다. 총 측정 생성은 120장이며 별도 warm-up이 있다. 연구 분모에 들어가는 이미지는 0장이다. 각 후보에서 최종 uint8 RGB의 **모든 픽셀이 동일**하고 각 step response·delta norm이 serial 대비 `atol=1e-5, rtol=1e-4` 이내인지를 본다. OOM·비유한 값·불일치가 있으면 보수적으로 후보를 제외한다. 조건을 만족하면서 두 구간 모두 빨라야 추천 대상이다. 두 ROI·24개 seed에서 얻은 판정이므로 실제 독립 guide와 나머지 ROI에서 고정한 소규모 sentinel을 다시 통과해야 production에 적용한다. 하드웨어·라이브러리 간 차이도 확인할 수 있게 새 serial과 보관 4090 PNG/trace의 오차를 따로 기록한다. 차이가 있을 때 parity 승인 전 자동 승격하지 않는다. [벤치마크](/share/nklab/users/mb4882/braindive_axon/perf/benchmark.py)

결과는 `logs/a40-<jobid>.<고유문자>/summary.json`에 기록된다. 세 장의 합산 images/s, 모드별 속도비, 초당 GPU utilization 표본, 보드 사용량과 allocator allocated/reserved peak, 생성/쓰기 초, UNet·VAE decoder·ViT forward GPU 이벤트 시간, 모델 초기화, 128개 실제 FIT 이미지의 두 optimizer update와 파라미터 최대 오차를 제공한다. backward·scheduler 시간은 forward 계측에 포함되지 않는다. CPU preload, evaluation cache 최초 채우기와 재사용 시간도 분리한다. 느린 GPU를 포함하는 실제 동시 구간을 분모로 삼는다. 세 장 합산 속도가 R images/s라면 생성 벽시계 시간은 20,000/(3,600R), 120,000/(3,600R)시간이다. 세 장 속도에 다시 3을 곱하지 않는다. queue, 중단, 최종 scoring·QC 시간은 더해야 한다. CPU 데이터와 4090 기록만으로 A40 이용률 또는 속도를 산정하지 않았다.

## 범주당 생성 수를 결정하는 근거

원논문은 한 참가자·ROI에서 1,000장 중 상위 100·200장과 상위 예시를 보고했다. 500장 중 상위 50장은 같은 백분율이지만 순위 문턱, tail 추정 오차, Fig. 4의 극값 분포가 달라진다. 500장 중 상위 100장을 쓰면 평가 백분율까지 바뀐다. LAION의 자연 이미지 풀과 참가자 수, food ROI 부재 등도 기존 보고서대로 표시해야 한다. [원논문 Table 1 및 Fig. 4](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ef0c0a23a1a8219c4fc381614664df3e-Abstract-Conference.html)

기존 γ=130의 5명 × 4개 범주 × 1,000개 고유 seed에서 2,000회 비복원 표집했다. 매 draw마다 같은 seed 집합을 전 참가자·범주에 적용하고, 각 셀에서 원 guide 점수로 다시 순위를 매겼다. 동점은 seed순이다. 아래는 원래 100/1,000의 정확도와 부분집합 상위 10% 정확도 차이의 **절댓값 95백분위**다. 자연 비교값은 동일하여 차에서 사라진다. 효과의 부호·유의성·가장 잘 나온 범주를 선택 규칙에 사용하지 않았다. [분석 스크립트](/share/nklab/users/mb4882/braindive_axon/perf/pool_precision.py) · [전체 수치](/share/nklab/users/mb4882/braindive_axon/logs/pool-precision.json)

| 셀당 후보 수 | 상위 10% 이미지 | 셀별 오차 중 최대 | 참가자 평균 후 범주별 오차 중 최대 |
|---:|---:|---:|---:|
|100|10|30.0%p|13.6%p|
|250|25|18.0%p|8.0%p|
|500|50|10.0%p|4.6%p|
|750|75|6.7%p|2.7%p|
|1,000|100|0.0%p|0.0%p|

1,000에서 0인 이유는 같은 보관 표본 전체와의 비교이기 때문이다. 무한 seed 모집단의 오차, 독립 guide의 power, 새로운 Tau/Cluster의 효과 또는 허용 가능한 오차를 의미하지 않는다. 비복원 비교에는 유한모집단 보정이 들어가므로 새 seed 집합의 오차를 작게 볼 수 있다. 순위가 이미 정해진 독립 Bernoulli 100개라는 단순 가정만으로도 최악의 표준오차는 5%p, 50개면 7.1%p다. 이는 설계의 참고척도이며 순위 선택·공유 seed·피험자 의존성을 반영한 신뢰구간이 아니다. 참가자 5명의 모집단 불확실성은 이미지 수를 늘려도 사라지지 않는다.

**실행 결정.** 직접 replication은 1,000장/셀을 유지한다. 논문과 같은 규모의 generalization을 주장하는 현재 기본안도 Tau·Cluster 1,000장/셀로 잠근다. 65개 encoder 중 생성에 필요한 것은 35개이고 Random·OOD 30개에는 기본안에서 생성 예산을 쓰지 않는다. 같은 풀로 상위 10%, 20%, all-seed, 독립 reranking, 인간평가 후보를 구성한다. 다른 γ, 동일 encoder의 voxel subset, 새 evaluator를 위해 무조건 재생성하지 않는다. guide의 gradient 자체가 달라지면 새 생성이 필요하다.

Generalization의 목적이 참가자별 paper-scale tail에서 **사전 정의된 집단 평균의 정밀도**로 바뀔 경우에는 더 적은 수가 가능하다. 허용할 seed 오차(%p)와 최소 중요 차이, 참가자·fold 가중, 기본/보조 estimand를 먼저 정하고, held-out 효능 결과를 가린 독립 calibration으로 *셀별 또는 paired fold contrast*의 Monte Carlo 오차를 확인한다. 하나의 N을 모든 범주·fold·참가자에 적용한다. 별도 calibration이 없거나 기준에 못 미치면 기본 1,000을 유지한다. 500을 사전 승인할 경우 일반화 생성은 120,000→60,000장이고 replication은 그대로다. 500의 선택은 이번 보관 replication의 4.6%p 수치 하나로 정당화되지 않는다. 본 실험 중간의 유의성·부호 또는 예쁜 이미지 수에 따라 늘리거나 멈추지 않는다.

## 최종 실행 순서와 예산

1. 데이터·split·독립 fLoc 축과 FIT-only 프로토콜을 고정한다. cpu 검증과 A40 벤치마크는 별도로 진행할 수 있다. 기존 M readout은 이 벤치마크의 engineering fixture로만 쓴다.
2. 준비된 라이브러리와 모델 cache에서 벤치마크를 실행한다. serial부터 보관 fixture와 비교하고 batch/precision, training update, eval feature parity를 판정한다. 3장 동시 실측과 stage별 시간을 보고 생산 모드를 정한다. 차이가 해결되지 않은 후보는 baseline으로 되돌린다. kernel settings와 패키지·weight 신원을 모드와 같이 잠근다.
3. 새 축·train-only 전처리와 checkpoint 계속 쓰기를 연결한 뒤, 사전 지정 pilot을 포함하는 65개 encoder fit을 세 장에 분산한다. 원래 증강, batch 64, AdamW, epoch 100, 마지막 독립 평가를 유지한다. CUDA 최적화의 수치 허용치는 seed와 참가자별 최종 readout·validation prediction에서도 검증한다. test는 모드 선택에 쓰지 않는다. 증강 없는 정적 feature로 ridge를 한 번에 푸는 방법은 별도의 모델이다.
4. 승인된 35개 guide의 checkpoint/voxel 신원이 맞을 때만 replication 20,000장, generalization 120,000장을 진행한다. 고유 key로 재개하며 중복 생성·재채점을 피한다. 다른 참가자 evaluator와 동일한 자연 이미지에 대한 고정 특징은 필요한 scorer별로 재사용한다. historical budget으로는 생성 약 365 GPU-h, fit 약 17–30 GPU-h다. 과거 GPU 성능을 그대로 대입하고 세 장이 계속 바쁘다고 가정한 단순 환산은 합계 약 127–132시간이다. A40에서 보장되는 완료시간은 실제 측정 후 산정한다. 사람 평가, 추론·분류, 대기열과 I/O 변동은 별도다.
