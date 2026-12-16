# RTX 5080 인양 실험

[실험 결과와 검증 방법](benchmarks/gpu_lift/README.md) · [1단계 DOT 준비](DOT_STAGE1.md)

처음 재현할 때는 아래 순서로 진행한다. 각 실행은 새 결과 폴더를 만든다. 기존 실행을 이어갈 때는 해당 명령에 `--resume`을 추가한다. `--plan`으로 입력과 예정 건수를 먼저 확인할 수 있다.

| 단계 | 명령 | 대상 |
|---|---|---|
| 1. GPU 환경 준비 | `bash run_gpu.sh setup` | 기존 CPU 환경 위에 별도 설치 |
| 2. 120 g 기준 실행 | `bash run_gpu.sh frozen --hybrid --no-settle --workers 4` | 1,624건 |
| 3. 물체별 질량 | `bash run_gpu.sh mass --workers 4` | 기준 실행과 질량 파일이 있는 1,336건 |
| 별도 비교 · 위치 추적 | `bash run_gpu.sh tracking` | 120 g에서 DOT 인양에 실패한 1,116건 |
| 별도 비교 · 상승 시점 | `bash run_gpu.sh timing` | 그중 압착 종료 때 접촉력이 부족한 131건 |

위치 추적과 상승 시점 실험은 각각 2번의 결과를 읽는다. 물체별 질량 실험과 독립적이다. 표에 적은 건수는 2026-12-16 기록 기준이며, 재실행 시 GPU 수치 차이로 실패 사례 목록이 달라질 수 있다.

기존 CPU 실행기와 실험 결과를 유지하고 별도 실행기에서 MuJoCo Warp를 사용한다. GPU를 찾지 못하거나 GPU 계산에 오류가 나면 오류를 보고한다. CPU 재시도로 결과를 대체하지 않는다.

## 기존 12건에서 CPU와 GPU 비교

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh pilot
```

Apple 0번, Lemon 1번, Cactus2 1번 시연에 2·3·4·5지를 적용한다. 입력은 `runs/timestep_check/inputs`에 보관한 과거 12건이다. 후보 하중 24개를 같은 순서로 평가한다. DOT 인양이 실패한 3건도 로봇손을 평가한다.

- DOT은 물체와 손에 해당하는 하중 후보를 GPU에서 동시에 계산한다. CPU는 동일한 후보를 한 프로세스에서 순차적으로 평가한다. 한 후보라도 성공하면 해당 사례는 성공이다. 기존 탐색 순서에 따라 첫 성공을 선택하고, 전부 실패하면 기존 진단 기준으로 한 시도를 선택한다.
- 로봇손 비교에는 양쪽 모두 기존에 저장한 동일한 DOT 측정 기록을 쓴다. Torque + Posture의 α는 0.25, 제어 간격은 2 ms, 물리 간격은 0.25 ms이다. CPU와 GPU에서 각자 선택한 DOT을 손에 연결해 비교하면 힘 입력과 적분 방식의 영향이 섞인다.
- `runs/gpu_pilot_both/report.md`에서 손별 성공 건수, 전체 계획 건수, CPU·GPU 판정 일치율, 후보별 일치율, 처리 시간을 확인한다. `summary.csv`에서 개별 결과와 `cpu_reproduced_archive`를 확인한다. 이 열은 CPU가 저장된 선택 인덱스와 성공 판정을 재현했는지 표시한다.
- 한 부분만 측정하려면 `--stage dot` 또는 `--stage hand`를 사용한다. 한 사례는 `bash run_gpu.sh pilot --cases lemon --fingers 2 --output runs/gpu_pilot_lemon2`로 실행한다.

## 확정한 DOT으로 실험

`frozen`은 `runs/dot_stage1_all`에 저장한 물체 좌표계의 DOT 위치, 법선, 손가락 대응을 고정한다. 이 1,624건에는 이미 최대 10 mm의 보정이 들어 있다. 기본 설정에서는 물체를 탁자에 정착시킨 다음 충돌과 평형을 다시 검사한다. 정적 평형 미충족만으로 인양을 건너뛰지 않는다. 정착 실패, 충돌, 손 초기 자세 확보 실패는 미측정으로 구분한다.

### 사전 정지 검사 없이 전체 평가

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh frozen --hybrid --workers 4 --no-settle
```

모든 시연에서 1단계의 `reference_pose.npy`를 DOT 및 로봇손의 공통 시작 자세로 쓴다. 영상의 물체 방향을 유지하고 물체 최저점이 탁자에 닿도록 높이만 보정한 자세다. 후보 자세 탐색과 연속 0.6초 정지 검사를 생략한다. 기존에 정착하지 못한 시연을 포함해 1,624건 모두 같은 방식으로 평가한다.

물체는 중력과 접촉에 따라 자유롭게 움직인다. DOT 인양 동작에 포함된 0.3초 초기 구간, 충돌 검사, 정적 평형 기록, 하중 후보 생성 규칙, 로봇손 제어와 성공 기준은 기존과 같다. 물체가 기울거나 굴러가면 접근 중 접촉을 잃을 수 있다.

결과는 `runs/gpu_frozen_both_hybrid_no_settle/`에 따로 쓴다. `summary.csv`의 `initial_balanced`는 1단계 자세에서의 정적 평형이고 `initial_collision`은 이 자세에서의 충돌로 인한 미측정이다. 기존 결과와 비교할 때에는 `case`와 `fingers`를 기준으로 짝을 맞추고 전체 1,624건과 양쪽 모두 판정된 사례의 성공률을 구분한다.

중단 후에는 이 명령으로 이어간다.

```bash
bash run_gpu.sh frozen --hybrid --workers 4 --no-settle --resume
```

### HRDexDB가 공개한 물체별 질량으로 재평가

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh mass --workers 4
```

기존 120 g 실험과 같은 A 방식으로 최초 DOT 중심을 고정하고 0.75초에 상승을 결정한다. 1단계 DOT 위치, 초기 자세, 손가락 대응, 마찰계수, 힘 상한 및 손 제어 α 0.25를 유지한다. GPU에서 DOT을, CPU 작업자 4개에서 로봇손을 평가한다. 정적 평형을 통과해야 인양할 수 있다는 조건은 없다.

HRDexDB가 공개한 질량을 시뮬레이터와 하중 계산에 모두 제공한다. MuJoCo에서 물체 관성을 다시 계산하고, 정적 평형과 하중 후보의 중력항, 인양 시작 및 성공 판정에 해당 물체의 무게를 쓴다. 하중 후보 수와 선택 결과는 달라질 수 있다. 기존 DOT을 그대로 쓰므로 질량이 DOT 생성에 미치는 영향과 영상만으로 질량을 추정하는 성능은 평가하지 않는다.

전체 94종 406개 시연 중 질량을 확인한 75종 334개 시연을 2·3·4·5지에 각각 적용한다. 총 1,336/1,624건이다. [질량이 누락된 19종](benchmarks/hrdexdb_mass/missing.csv)은 양쪽에서 제외한다. 비교 대상은 기존 120 g 실험 `runs/gpu_frozen_both_hybrid_no_settle`의 같은 시연과 같은 손이다. 기존 오류와 미측정 사례도 새 실험에 포함하고, 성공 여부 변화는 양쪽 판정이 모두 있을 때만 집계한다.

- `bash run_gpu.sh mass --plan`으로 대상을 확인한다. 중단한 경우 `bash run_gpu.sh mass --workers 4 --resume`으로 미완료 또는 오류인 사례를 이어간다.
- `runs/gpu_frozen_both_hybrid_no_settle_hrdex_mass/mass_comparison.md`에서 전체와 손별 성공 건수, 공통 판정 수, 성공과 실패가 뒤바뀐 건수를 확인한다. 같은 폴더의 `mass_comparison.csv`에 질량과 사례별 판정이 있다. `report.md`는 새 실험의 유효 판정 수, 오류 및 미측정 건수를 보여준다.
- [HRDexDB 공식 설명](https://huggingface.co/datasets/HRDexDB/HRDexDB/blob/cf972925eab6645202b53e79385ea5ce84c787a6/README.md#object-masses)에 따르면 원본 표에는 단위 표기가 없어 제작진이 값의 크기를 근거로 kg으로 해석했다. [공식 JSON](https://huggingface.co/datasets/HRDexDB/HRDexDB/blob/cf972925eab6645202b53e79385ea5ce84c787a6/metadata/object_masses.json)의 `mass_kg`를 변환 없이 사용한다. 이 PC에는 다운로드한 파일이 있다. 다른 환경에서는 아래처럼 같은 버전을 준비한다.

```bash
mkdir -p data/hrdexdb
curl -fSL https://huggingface.co/datasets/HRDexDB/HRDexDB/resolve/cf972925eab6645202b53e79385ea5ce84c787a6/metadata/object_masses.json -o data/hrdexdb/object_masses.json
```

### 기존 DOT 인양 실패 사례에만 위치 추적 적용

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh tracking
```

`runs/gpu_frozen_both_hybrid_no_settle`의 고정 목표 결과를 A로 쓴다. 전체 1,624건 중 DOT 성공 502건과 GPU 오류 6건을 제외한 1,116건이 대상이다. 이 중 271건은 상승을 시작하지 못했고 845건은 상승 후 실패했다. 로봇손 인양 성공 여부는 대상 선정에 사용하지 않는다.

| 방식 | 초기 0.30초 및 압착 0.45초 | 상승 1.00초 및 유지 0.85초 |
|---|---|---|
| A | 최초 DOT 중심 고정 | 최초 중심에서 10 cm 수직 상승 |
| B | 물체의 현재 위치와 회전 추적 | 압착 종료 자세에서 목표를 고정하고 10 cm 수직 상승 |
| C | B와 동일 | 수평 이동과 회전을 추적하며 물체 원점의 목표 높이를 압착 종료 높이에서 10 cm 올림 |

각 제어 스텝에서 직전 물체 자세로 물체 좌표계의 DOT 중심을 월드 좌표로 바꾼다. 중심에는 반지름 4 mm와 기존 표면 보정량을 포함한다. 상승 조건이 충족되지 않으면 두 방식 모두 압착을 계속하고 상승 명령을 주지 않는다. 법선력 제어, 감쇠, 수직 속도 명령과 성공 기준은 그대로 둔다. 수평 속도와 각속도에 대한 추가 보상은 없다. C에서는 물체가 옆으로 미끄러지거나 회전하면 목표도 따라갈 수 있다.

B와 C는 각자 1,116건의 같은 하중 후보 4,489개를 독립적으로 평가한다. A에서 저장한 물체 자세, 충돌 형상, DOT 중심, 하중 순서를 실행 전에 사례별로 대조한다. 같은 물체와 손의 시연을 GPU에서 묶어 처리하고 로봇손 제어는 실행하지 않는다. 결과는 `runs/gpu_dot_tracking_failed/`에 저장한다.

- `report.md`에 손별, 기존 실패 단계별 성공 건수와 B·C의 공통 성공 및 단독 성공 건수를 기록한다. 여기서 성공률은 기존 실패 사례 중 성공한 비율이다. 기존 성공 사례의 유지 여부는 전체 재평가가 필요하다.
- `summary.csv`에는 방식별 판정, 선택한 하중 인덱스, 상승 시작 시점 대비 물체 원점의 최대 수평 이동량(mm)과 회전각(도)이 들어간다. 상승 미개시 사례의 이동량과 회전각은 비워둔다. 각 궤적 폴더의 `dot/gpu/batch.npz`에서 `goals`로 실제 목표 중심을 확인한다.
- `bash run_gpu.sh tracking --plan`으로 대상만 확인한다. 중단 후 `bash run_gpu.sh tracking --resume`은 각 방식에서 미완료 또는 오류인 사례만 다시 평가한다. A의 판정이 달라지면 별도 `--output` 경로를 사용한다.

### 압착 중 접촉이 안정되면 바로 상승하는 실험

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh timing
```

기존 A에서 전체 1,624건 중 502건이 인양에 성공했고 1,116건이 실패했다. GPU 오류 6건은 별도로 분류했다. 실패 중 271건은 어떤 하중 후보에서도 상승을 시작하지 못했다. 이 가운데 0.75초 시점에 모든 후보에서 DOT 한 개 이상의 물체 접촉 법선력이 0.05 N 미만인 131건을 먼저 비교한다. 대상 선정에는 위치 오차로 걸러내기 전의 측정 법선력을 사용한다. 손별로 2지 28건, 3지 24건, 4지 38건, 5지 41건이다.

| DOT 기준 위치 | 0.75초에 한 번 판정 | 압착 중 20 ms 연속 충족 시 판정 |
|---|---|---|
| A는 최초 위치에서 수직으로 상승한다 | A_fixed | A_ready |
| B는 상승 직전까지 물체 자세를 추적하고 그 위치에서 수직으로 상승한다 | B_fixed | B_ready |

네 조건을 같은 입력과 하중 목록으로 독립 실행한다. 조건마다 131건에 하중 후보 519개를 사용한다. 합계는 524건의 방식별 판정과 2,076회의 하중별 시도다. DOT 생성, 정적 평형 판정, 법선력 명령의 증가 곡선과 상한은 그대로 둔다. 로봇손은 실행하지 않는다.

- 시뮬레이션 시작 기준 0.302초부터 0.750초까지 압착 상태를 2 ms 간격으로 관측한다. 모든 DOT이 지정 위치에서 8 mm 이내로 물체를 누르며 각각 법선력 0.05 N 이상을 내야 한다. DOT과 탁자 사이 및 DOT끼리의 간섭력은 각각 0.05 N 미만이어야 한다. 물체는 탁자에서 지지받거나 기존 기준에 따라 DOT으로 무게가 전달되어야 한다.
- `ready`는 이 조건을 11회 연속 관측하면 20 ms 경과로 판정하고 다음 제어 주기부터 상승한다. 접촉 조건이 깨지면 시간을 다시 센다. 0.750초까지 충족하지 못하면 상승 미개시로 기록한다. 20 ms는 이번 비교에 정한 초기값이다.
- 상승 명령은 1초 동안 10 cm이고 이후 0.85초간 유지한다. 마지막 0.4초 동안 8 cm 이상의 상승량과 탁자 이격 거리, 지정 접촉과 하중 지지 조건을 만족해야 성공이다. 한 후보라도 성공하면 해당 사례가 성공이다.
- 결과는 `runs/gpu_dot_timing_contact_20ms/report.md`와 `summary.csv`에 저장한다. `lift_started`는 상승 개시 여부, `dot_gpu`는 실제 인양 성공 여부다. `launch_s`는 선택한 후보의 상승 결정 시각이다. `archived_ready_s`는 기존 A 기록에서 확인한 최초 충족 시각이다. 이 비교는 실패 사례의 회복만 평가하므로 전체 성공률과 기존 성공의 유지 여부는 알 수 없다.
- `ready`의 `batch.npz`에서 `phases`는 하중 후보별 2차원 배열이다. `launch_frame`이 −1이면 상승하지 않았다. 각 행의 `valid_frames`개 관측만 판정에 사용하며 뒤의 `unused` 구간은 제외한다.
- `bash run_gpu.sh timing --plan`은 대상만 확인한다. `bash run_gpu.sh timing --resume`은 미완료 및 오류 항목을 재개한다. `--all-gated`는 상승 미개시 271건 전체를 별도 경로에서 비교한다. `--dwell-ms`는 0~448 ms 사이에서 2 ms 간격으로 바꿀 수 있다. 0은 조건을 처음 충족한 순간에 상승을 결정한다.

### 같은 시연에서 CPU와 GPU 비교

먼저 현재 DOT 중 같은 시연 12건에서 CPU·GPU를 비교할 수 있다.

```bash
bash run_gpu.sh frozen --cases apple/0 lemon/1 cactus2/1 --output runs/gpu_frozen_compare12
```

이 조건에서 두 로봇손 실행은 해당 사례의 CPU DOT에서 선택한 하나의 힘 기록을 공유한다. 따라서 CPU와 GPU의 물리 계산을 각각 검증할 수 있다.

### 전체 처리 시간을 줄이려는 경우

```bash
bash run_gpu.sh frozen --hybrid --workers 4
```

같은 물체와 손에서 시연과 하중 후보를 한 번에 GPU로 계산한다. 초기 자세와 접촉 목표는 시연별로 분리한다. CPU 작업자 4개가 GPU에서 선택한 힘 기록을 받아 손 초기 자세와 인양을 계산하는 동안 GPU는 다음 묶음을 진행한다. 결과는 `runs/gpu_frozen_both_hybrid/report.md`와 `summary.csv`에 저장한다. CPU 작업자는 `--workers`로 변경할 수 있다. 이 조건은 CPU·GPU 쌍별 검증을 생략한다.

중단한 실행은 아래 명령으로 이어간다. 첫 줄은 저장된 판정과 남은 그룹 수만 확인하고, 둘째 줄이 실험을 재개한다.

```bash
bash run_gpu.sh frozen --hybrid --workers 4 --resume --plan
bash run_gpu.sh frozen --hybrid --workers 4 --resume
```

`--hybrid`와 `--gpu-only`에서는 입력 목록에 떨어져 있는 같은 물체의 시연을 먼저 모은다. 손 모델과 물리 형상이 일치하고 초기 자세와 충돌 검사를 통과한 시연끼리 GPU에서 함께 계산한다. 로그의 `cases`는 실제 묶인 시연 수이고 `GPU worlds`는 그 시연들의 하중 후보 수를 합한 값이다. 결과표는 입력 목록 순서를 유지한다.

재개 시 `pairs/`에 저장된 손별 판정을 먼저 확인한다. 한 시연에서 5지만 끝났다면 2·3·4지만 준비한다. `unsettled`와 `resting_collision`은 미측정으로 기록돼 재개 대상에서 제외된다. 이전 실행기에서 이 버전으로 처음 재개할 때는 기존 설정을 `config.before_object_batches.json`에 보관한다. 입력, 물리 계산 코드, 장치, 실험 조건이 달라지면 재개를 중단한다.

### GPU에서 물리 적분을 모두 수행하는 경우

```bash
bash run_gpu.sh frozen --gpu-only
```

DOT과 로봇손의 모든 적분을 GPU에 맡긴다. 로봇손은 매 제어 주기에 CPU와 GPU 사이에서 상태를 주고받으므로 단일 장면에서 더 오래 걸릴 수 있다. DOT만 평가하려면 `--stage dot`을 추가한다. 이 조건은 손의 역기구학을 요구하지 않는다.

### 결과 해석

- 로봇손은 DOT 성공 여부와 무관하게 손 초기 자세가 가능한 사례를 평가한다. 입력은 DOT 성공 후 측정한 힘, 상승 개시 후 실패한 궤적에서 측정한 힘, 상승하지 못해 명령만 있는 경우로 분리한다. 명령만 있는 진단은 접촉력 전달 성공률과 구별한다. 손 제어는 여전히 DOT에서 고른 시도에 의존한다.
- 로봇손 기본 판정은 마지막 0.4초 동안 높이 8 cm 이상을 유지하고 지지 조건을 충족하는 물리적 인양이다. 엄격 판정은 CSV의 `hand_cpu_strict`, `hand_gpu_strict` 열에 기록한다. DOT의 지정 접촉 판정과 구분해 해석한다.
- 시작 자세 준비, 정적 평형 및 손 자세 계산은 CPU에서 수행한다. DOT 인양은 접촉력 피드백, 물리 적분과 최저점 계산을 GPU에서 처리하고 CPU에서 기존 `LiftEvidence`로 판정한다. 로봇손 GPU 모드는 제어 주기당 8회 적분을 CUDA에서 수행하고, CPU가 관측과 제어를 담당한다.
- GPU는 단정밀도를 사용하며 MuJoCo Warp 0.0.2는 솔버 허용 오차를 최소 10⁻⁶으로 설정한다. 힘줄 구동은 GPU용 모델 복사본에서 희소 행렬을 사용한다. CPU와 수치 및 접촉 판정이 달라질 수 있다.
- 처음 보는 모델은 CUDA 커널을 컴파일하므로 첫 실행이 길어질 수 있다. 시간비에는 각 단계의 준비와 파일 저장이 들어간다. 일괄 실행 시간은 시뮬레이션 수에 비례해 사례별로 배분한다. `dot_rollout_s`는 CUDA 그래프 시간이다. 병렬 실행 전체 경과 시간은 각 `batch_*/timing.json`의 `wall_s`로 확인한다.
- 전체 실험에는 새 출력 경로를 사용한다. 진행 상황은 `pairs/`에 건별로 저장한다. 같은 명령에 `--resume`을 붙이면 완료한 판정을 유지하고 오류나 미완료 사례를 다시 처리한다. 다른 실험은 `--output`으로 구분한다. `--plan`은 물리 계산과 결과 저장 없이 실행 계획을 확인한다.

## 환경

이 PC에는 설치해 두었다. 다른 컴퓨터에서 기존 CPU 실험용 `.venv`와 모델, 데이터를 준비한 뒤 아래 명령을 실행한다.

```bash
bash run_gpu.sh setup
bash run_gpu.sh smoke
bash run_gpu.sh pilot --plan
```

`setup`은 `~/.cache/iros2027-gpu/venv`에 `mujoco-warp==0.0.2`와 `warp-lang==1.11.0`을 설치하고 기존 `.venv`의 MuJoCo 3.3.7과 나머지 패키지를 읽는다. `IROS_GPU_ENV`로 별도 환경의 위치를 정할 수 있다. `smoke`는 임시 큐브에 두 가지 하중을 가해 CPU와 CUDA 판정을 확인한다. 실제 실험 결과는 만들지 않는다.

```bash
CGR_MODEL_DIR="$PWD/models" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ~/.cache/iros2027-gpu/venv/bin/python -B -m unittest discover -s tests -p 'test_gpu*.py'
```
