# RTX 5080 인양 실험

[실험 결과와 검증 방법](benchmarks/gpu_lift/README.md) · [1단계 DOT 준비](DOT_STAGE1.md)

처음 재현할 때는 아래 순서로 진행한다. 각 실행은 새 결과 폴더를 만든다. 기존 실행을 이어갈 때는 해당 명령에 `--resume`을 추가한다. `--plan`으로 입력과 예정 건수를 먼저 확인할 수 있다.

| 단계 | 명령 | 대상 |
|---|---|---|
| 1. GPU 환경 준비 | `bash run_gpu.sh setup` | 기존 CPU 환경 위에 별도 설치 |
| 2. 120 g 기준 실행 | `bash run_gpu.sh frozen --hybrid --no-settle --workers 4` | 1,624건 |
| 3. 물체별 질량 | `bash run_gpu.sh mass --workers 4` | 기준 실행과 질량 파일이 있는 1,336건 |
| 별도 비교 · 접촉력 QP | `bash run_gpu.sh qp --workers 4` | 물체별 질량을 확인한 1,336건 × 2조건 |
| 별도 비교 · 압착력 유지 | `bash run_gpu.sh preload --workers 4` | C·D를 읽고 E만 1,336건 |
| 별도 비교 · 법선 감쇠 | `bash run_gpu.sh damping --workers 4` | E를 읽고 G·F·H를 각 1,336건 |
| 원본 메시와 G 제어 통합 | `bash run_gpu.sh mesh --workers 4` | G와 같은 1,336건에 조건 I 적용 |
| 초기 접촉 자세와 IK | `bash run_gpu.sh ik --workers 6` | I의 DOT 성공 569건에 조건 J 적용 |
| 로봇손 초기 접촉 보정 | `bash run_gpu.sh contact --workers 6` | J의 손 인양 실패 242건에 조건 K 적용 |
| 인양 중 접촉 유지와 수직력 보정 | `bash run_gpu.sh support --workers 6` | J 실패 242건에서 K와 L 비교 후 569건으로 확장 가능 |
| 손목 회전에 따른 DOT 중심 높이 보정 | `bash run_gpu.sh pivot --workers 6` | K와 L의 판정이 있는 J 실패 242건에 M 적용 |
| 실제 접촉에 따른 힘 재분배 | `bash run_gpu.sh allocate --scope common --workers 6` | J·K·L·M 공통 1 mm 미만 140건부터 N 적용 |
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

### 접촉력 QP의 질량 입력 비교

**질문** 같은 물체를 들어 올릴 때 힘을 계산하는 단계에서 질량을 알면 성공 건수가 늘어나는가?

| 조건 | 시뮬레이션 질량 | 접촉력 계산에 제공하는 질량 | 사례별 DOT 시도 |
|---|---|---|---|
| A · 기존 기록 | 120 g | 120 g | 기존 후보 여러 개 |
| B · 기존 기록 | HRDexDB | HRDexDB | 기존 후보 여러 개 |
| C · QP | HRDexDB | 120 g | 1회 |
| D · QP | HRDexDB | HRDexDB | 1회 |

질량 입력의 효과는 **C와 D**로 비교한다. A와 B는 [저장된 사례별 판정](benchmarks/gpu_lift/frozen.csv)에서 읽는다. 기존 방식은 여러 후보 중 하나라도 성공하면 성공으로 기록했으므로 B와 D는 시도 횟수도 다르다.

위의 질량 파일과 `runs/dot_stage1_all`의 확정 접촉점, 로봇손 모델과 2지 보정 파일이 필요하다. 전체 1,624건에서 질량이 없는 19종 288건을 네 조건 모두에서 제외한다. 나머지 75종 334개 시연에 2·3·4·5지를 각각 적용한다.

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh qp --plan
bash run_gpu.sh qp --workers 4
```

한 번에 C, D 순서로 실행한다. DOT은 GPU에서 물체와 손별로 묶어서 처리하고 로봇손은 CPU 작업자 4개로 병렬 처리한다. 중단 후에는 `bash run_gpu.sh qp --workers 4 --resume`을 사용한다. C와 D 각각의 미완료 사례와 오류만 재시도한다.

소규모 점검은 별도 경로에 저장한다. 이 명령은 조건당 12건을 평가한다.

```bash
bash run_gpu.sh qp --workers 4 --cases apple/0 attached_container/0 lemon/0 \
  --output runs/gpu_force_qp_small
```

#### 힘 계산과 전달

[최적화 코드](video_grasps/gpu_lift/force_qp.py)는 1단계의 DOT 위치, 표면 법선, 물체의 무게중심으로 손가락마다 법선력과 두 접선력 성분을 구한다. 상승 명령은 기존 10 cm, 1초의 3차 곡선이다. 최대 상향 가속도 0.6 m/s²를 사용해 한 번 계산한다.

$$
\min_{f_i}\ \left\|\sum_i f_i - m(g+0.6)e_z\right\|^2
+ \frac{\left\|\sum_i (p_i-p_{COM})\times f_i\right\|^2}{L^2}
+ 10^{-3}\sum_i\|f_i\|^2
$$

여기서 $L$은 각 접촉점과 무게중심 사이 거리의 제곱평균제곱근이며 최솟값은 1 mm다. 기존 LP의 계획 마찰계수 0.62와 법선력 범위 0.15~2.5 N을 사용한다. 마찰 원뿔을 내접 팔각형으로 근사하고 SciPy SLSQP로 이차계획 문제를 푼다. 세 번째 항은 과도한 힘을 억제하기 위한 초기 설정이다.

합력과 토크의 잔차가 남아도 해를 사용한다. 수치 해석이 실패하면 해당 사례에 오류를 남기고 다음 사례를 진행한다. 다른 힘 후보를 추가로 시도하지 않는다. DOT에는 해의 법선력만 압착 목표로 전달한다. 접선력은 기존 상승 제어와 접촉 마찰에 따라 발생한다. 예측한 힘 벡터와 시뮬레이션에서 측정한 힘은 다를 수 있다.

1단계 자세, 0.75초 상승 판정, DOT 위치 제어와 Torque + Posture의 α 0.25는 공통이다. DOT이 상승하면 로봇손에 DOT 측정력을 전달한다. 기존과 같이 상승을 시작하지 못한 경우에도 손을 별도로 평가하며, 이때의 입력은 압착 명령이다. 두 단계가 모두 성공한 건수와 손의 단독 성공 건수를 구분한다.

#### 결과 확인

- `runs/gpu_force_qp/comparison.md`에 전체·손별·질량별 성공 건수와 전체 대상 수, C와 D의 공통 판정 수 및 성공 변화가 표시된다. 진행 중에는 미처리 사례도 전체 분모에 포함된다.
- `comparison.csv`에서 한 행은 같은 시연과 손이다. `object_mass_kg`는 C·D 공통 시뮬레이션 질량이고 `C_planner_mass_kg`, `D_planner_mass_kg`는 각 조건의 최적화 입력이다. 결과 열의 빈칸은 판정이 없는 사례다.
- `C/summary.csv`와 `D/summary.csv`에는 법선력 목표, 계획된 합력·토크 잔차, 손끝 명령 제한 건수, 모터 포화 프레임 수가 있다. `tip_clipped_by_finger`는 압착·상승·유지 중 PI 보정 직후 2.5 N을 초과한 횟수를 손가락 순서대로 기록한다. `tip_clipped_excess_n`은 초과분의 평균이다.
- 두 조건의 `batch_*/_prepared/<물체>/<시연>/<손가락 수>f/selection.json`에는 최적화가 예측한 접촉력 벡터와 DOT에 보낸 법선력이 있다. 실제 측정력은 같은 실행의 `traces/<물체>/<시연>/<손가락 수>f/dot/gpu/batch.npz`에 있다.

### E 조건에서 압착력 유지

가벼운 물체에서 접촉이 끊기는 원인을 확인하기 위해 D의 QP에 손끝별 압착력 기준값을 넣는다. C에서 성공했으나 D에서 실패한 사례는 DOT 114건, 로봇손 90건이었다. 둘 다 전부 120 g 미만이었다. E는 질량을 확인한 전체 1,336건을 평가해 무거운 물체에서의 성능도 함께 점검한다.

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh preload --plan
bash run_gpu.sh preload --workers 4
```

C와 D는 `runs/gpu_force_qp`에서 읽고, E만 `runs/gpu_force_qp_preload/E`에 저장한다. 다른 경로에서 실행한 C·D를 사용하려면 `--qp-baseline`으로 해당 실행의 상위 폴더를 지정한다. 중단 후에는 `bash run_gpu.sh preload --workers 4 --resume`으로 재개한다. 입력, 기준 실행의 기록, 압착력 설정을 확인한 뒤 미완료 및 오류 사례를 다시 시도한다.

**최적화 설정**  D의 목적함수에서 힘 크기에 대한 항만 다음과 같이 바꾼다.

$$
10^{-3}\sum_i \left[(f_{n,i}-p)^2+\lVert f_{t,i}\rVert^2\right]
$$

여기서 $p$는 모든 물체와 손에 공통으로 쓰는 법선력 기준값이다. 첫 실험은 $p=1.0$ N으로 설정했다. 평형과 마찰 조건에 따라 손끝별로 이보다 작은 힘도 선택할 수 있다. 기존의 법선력 하한 0.15 N, 상한 2.5 N을 유지한다. 질량, 접촉점, 상승 가속도, 힘·토크 잔차 및 손 제어는 D와 같다. 한 사례마다 QP를 한 번 풀고 정적 평형 잔차가 남아도 같은 해로 인양한다.

기준값을 변경하려면 `--preload-n`과 새 `--output` 경로를 함께 지정한다. 허용 범위는 0.15~2.5 N이다. 아래 명령은 세 시연에서 2~5지를 적용하는 12건 점검용이다.

```bash
bash run_gpu.sh preload --workers 4 --preload-n 1.0 \
  --cases apple/0 attached_container/0 lemon/0 --output runs/gpu_force_qp_preload_small
```

**결과 확인**  `runs/gpu_force_qp_preload/comparison.md`에서 전체·손별·질량별 A~E 성공 건수와 계획 건수, D에서 E로 바뀐 판정을 확인한다. 마지막 표에는 C에서 D로 넘어가며 잃은 성공을 E가 회복한 비율과 새로 얻은 성공을 유지한 비율이 있다. 각 표의 공통 판정 수에서 오류와 미측정을 제외한다. `comparison.csv`의 `E_preload_n`은 기준값이고 `E_normal_loads_n`은 실제 QP가 선택한 손끝별 법선력 명령이다. `E/summary.csv`에는 합력·토크 잔차와 손가락별 명령 제한 횟수도 저장한다.

### E와 인양 중 법선 감쇠 비교

기존 `runs/gpu_force_qp_preload/E`의 결과를 읽는다. E의 성공과 실패를 모두 포함하고, 각 조건에서 같은 DOT, 초기 자세, 물체별 질량, QP 목표 법선력과 인양 궤적을 사용한다. 조건별로 한 번씩 독립 실행한다. 정적 평형 실패와 무관하게 기존 인양 개시 기준을 적용한다.

| 조건 | 인양 개시 후 법선 감쇠에 쓰는 속도 |
|---|---|
| E | 기존 DOT 절대속도 |
| G | DOT 속도에서 목표 수직 인양 속도를 뺀 값 |
| F | 0으로 설정해 법선 감쇠 제거 |
| H | DOT 속도에서 물체에 고정된 목표 접촉점의 속도를 뺀 값 |

압착과 인양 미개시 사례에는 기존 감쇠를 유지한다. 인양 개시부터 유지 구간 종료까지 선택한 조건을 적용한다. G는 유지 구간에서 목표속도가 0이므로 E와 감쇠식이 같다. H는 물체 좌표계에서 지정한 접촉점에 물체의 병진과 회전을 반영한다. 실제 접촉이 미끄러져도 지정점은 바뀌지 않는다. 모든 조건에서 접선 제어, 힘 제한, 로봇손 제어는 같다.

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh damping --plan
bash run_gpu.sh damping --workers 4
```

G, F, H 순서로 수행한다. 중단 시 같은 명령에 `--resume`을 추가한다. 기준 E가 다른 경로에 있으면 `--preload-baseline`에 E 폴더를 포함한 상위 디렉터리를 지정한다. G만 평가하려면 `bash run_gpu.sh damping --arms G --workers 4`를 사용한다. 이 경우 결과는 별도 폴더 `runs/gpu_force_qp_damping_G`에 저장된다.

전체 비교는 `runs/gpu_force_qp_damping/comparison.md`와 `comparison.csv`에 저장한다. 물체 최저점의 초기 대비 상승량과 탁자 위 높이 중 작은 값으로 3·5·8 cm 도달, 마지막 0.4초 높이 유지, 접촉·지지까지 유지를 나눠 집계한다. 3 cm 미만은 실패다. 기존 최종 성공은 8 cm에서 모든 조건을 유지한 경우다. E의 성공 유지율과 실패 복구율, 1 mm 이상 3 cm 미만까지 들었다가 탁자에 다시 닿은 사례의 복구율도 확인할 수 있다.

GPU 계산은 같은 조건에서도 작은 수치 차이가 생길 수 있다. 비교표의 인양 개시 판정 점검에서 E만 개시하거나 새 조건만 개시한 건수를 확인한다. 양쪽 모두 개시한 사례의 성공률도 함께 보고한다.

### 원본 메시와 G 제어 통합

조건 **I**는 [G의 고정 결과](benchmarks/gpu_lift/g_baseline.csv)와 같은 물체 75종, 시연 334개, 2~5지 총 1,336건을 평가한다. [입력 준비](DOT_STAGE1.md#입력-준비)를 마친 뒤 `runs/dot_stage1_all`의 완료 기록과 원본 관측, KP 모델을 사용한다. G를 재실행할 필요가 없다.

1. **접촉점 선정**은 [형상 실험 D](HULL_ABCD.md)의 원본 메시 투영·법선과 정밀 CoACD 충돌 형상을 쓴다. 영상의 HaCO와 근접도 관측, 고정 KP로 후보를 선정하고 [Position](CONTACT_POSITION.md)으로 손가락별 최대 10 mm까지 보정한다. 이전 Position과 같은 120 g 기준으로 위치를 선정한다. 정밀 분해 캐시가 있으면 검증 후 가져온다.
2. **초기화**는 시연의 수평 위치와 회전을 유지하고, 정밀 CoACD의 최저점이 탁자에 닿도록 물체의 수직 위치를 한 번 맞춘다. 물체 좌표계의 접촉점과 법선은 유지한다. 정착 대기 없이 DOT 충돌을 재검사한다.
3. **힘 계산과 인양**에는 HRDexDB의 물체별 질량을 적용하고 관성을 같은 비율로 조정한다. 정적 평형을 다시 기록하고, 평형에 실패해도 유효한 배치에는 QP를 한 번 적용한다. 각 DOT의 기준 압착력 1 N은 QP의 목표값이다. GPU DOT은 G와 같은 목표 인양 속도 기준 법선 감쇠를 쓴다. CPU에서 동일한 형상의 로봇손을 병렬 평가한다. 배치 실패나 계산 오류가 발생하면 해당 상태를 저장하고 다른 조건으로 대체하지 않는다.

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh mesh --plan
bash run_gpu.sh mesh --workers 4
```

첫 단계에서는 CPU 작업자들이 시연별로 접촉점을 생성한다. 두 번째 단계에서는 물체와 손 종류별로 GPU에서 DOT을 평가하며 CPU에서 로봇손을 평가한다. `--workers`는 각 단계의 CPU 작업자 수다. 진행 확인은 `bash run_gpu.sh mesh --status`, 중단 후 재개는 `bash run_gpu.sh mesh --workers 4 --resume`을 쓴다. 재개하면 설정·입력·결과 파일을 확인한 뒤 미완료 건과 계산 오류 건만 다시 처리한다.

| 범위 | 추가 옵션 | 기본 결과 폴더 |
|---|---|---|
| 전체 1,336건 | 없음 | `runs/gpu_mesh_G` |
| G에서 인양 개시 후 최대 상승이 1 mm 미만인 399건 | `--scope under1mm` | `runs/gpu_mesh_G_under1mm` |
| 위 399건 중 합력 방향 문제가 있던 114건 | `--scope direction` | `runs/gpu_mesh_G_direction` |

두 부분집합은 G의 실패를 분석하기 위한 표본이다. G에서 방향 실패를 진단할 때는 마찰 원뿔의 외접 24면 근사를 썼다. I의 보정 전후 합력 검사는 기존 Position의 내접 8방향 근사를 쓴다. 인양 성공 판정은 G와 I가 같다. 전체 성능은 기본 실행으로 평가한다. 각 실행은 독립적이며 재개할 때도 같은 범위를 지정한다. 특정 시연을 지정하려면 `--cases apple/0 --fingers 3 --output runs/mesh_apple_3f`처럼 별도 폴더를 지정한다.

전체 분모로 비교할 때는 **`comparison.md`**와 `comparison.csv`를 사용한다. DOT과 손의 성공, 두 단계 모두 성공, 기존 성공 유지와 실패 복구, 3·5·8 cm별 도달과 유지, 두 진단 집단의 결과를 구분한다. 미처리·미측정·오류도 계획 건수에 포함한다. `sites/report.md`는 보정 전후의 정적 진단이며 `I/report.md`는 판정 가능한 인양 사례의 상세 통계다. G와 I는 접촉점 선정과 충돌 형상이 함께 바뀌므로 결과 차이를 법선 하나의 효과로 해석할 수 없다.

### 초기 접촉 자세와 IK

조건 J는 I에서 저장한 DOT 궤적을 그대로 사용해 로봇손의 초기 접촉 자세가 전이 성능에 미치는 영향을 측정한다. 기존 I에서 전체 1,336건 중 DOT에 성공한 569건을 대상으로 한다. 이 중 로봇손 성공은 240건, 실패는 329건이다. 두 단계가 모두 성공한 비율은 240/1,336건이다. DOT 실패 후 별도로 측정한 손의 진단 결과는 이 지표에서 제외한다.

#### 실행 방법

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh ik --plan
bash run_gpu.sh ik --workers 6
```

- `--plan`은 대상과 입력 파일을 확인한다. 실행과 재개에는 `runs/gpu_mesh_G`의 설정, 비교표, I의 저장된 모델과 궤적이 필요하다.
- 진행 상황은 `bash run_gpu.sh ik --status`로 확인한다. 중단한 경우 `bash run_gpu.sh ik --workers 6 --resume`으로 이어간다. 계산 오류가 난 사례는 같은 조건으로 다시 처리한다.
- I의 실패 329건만 실행하려면 `--scope failures`, 그중 G에서 두 단계 모두 성공했던 82건만 보려면 `--scope regressions`를 추가한다. 각각 독립된 결과 폴더를 사용한다. 전체 실험 보고서에도 두 집단이 포함되므로 별도 실행은 선택 사항이다.
- 단일 사례는 `bash run_gpu.sh ik --cases apple/0 --fingers 4 --output runs/ik_apple_4f`처럼 지정한다. 부분 실행은 재개와 상태 확인 시에도 같은 범위 또는 출력 폴더를 지정한다.
- 저장된 GPU 결과를 읽고 CPU에서 병렬로 IK와 로봇손 물리 시뮬레이션을 실행한다. `--workers`는 CPU 작업자 수다. GPU 환경 설치나 DOT 재실행은 필요 없다.

#### 고정한 조건과 변경한 조건

물체 질량, 정밀 CoACD 형상, 기준 자세, 접촉점과 법선, 저장된 DOT의 힘·토크·인양 궤적을 고정한다. 기존 로봇손 제어기와 자세 보상 계수 0.25, 물리 계산 세분화 8회, 접근·압착·인양·유지 시간도 동일하다. 실험 코드와 결과 디렉터리를 분리해 I의 재개용 코드 해시와 결과를 보존한다.

1. [IK 최적화](experiments/contact_ik/solver.py)는 시연마다 손목 자세와 각 손가락의 관절 명령을 다시 계산한다. 패드 방향과 위치, 물체와의 간격·겹침, 손가락 간 충돌과 테이블 충돌을 함께 고려한다. 손끝별 목표 위치 오차가 8 mm를 넘으면 비용을 추가하고, 8 mm와 해당 손끝의 I 오차 중 큰 값을 넘는 부분에는 더 강한 비용을 준다. 이 비용은 오차를 줄이기 위한 항이다. 8 mm를 넘겨도 인양은 평가한다.
2. 모든 사례에 I의 계획된 닫힘 자세와 절반 열린 자세를 초기값으로 사용해 같은 목적함수를 최적화한다. 목적함숫값이 더 낮은 자세를 인양 전에 선택한다. 시작 손목 높이와 손가락 벌림을 조정하고 접근 과정의 일부 지점에서 간격과 충돌을 검사한다. 충돌 없는 시작 자세가 없으면 `no_clear_start`로 기록한다.
3. [손 재생](experiments/contact_ik/replay.py)은 선택한 자세로 한 번만 평가한다. 실패 후 I로 교체하거나 손가락별로 제어 계수를 다르게 설정하는 절차는 없다.

#### 결과 읽기

기본 결과는 `runs/contact_ik_J/comparison.md`와 `comparison.csv`에 저장한다. 전체 1,336건 대비 두 단계 성공과 569건 대비 로봇손 전이 성공을 구분한다. 시작 자세 미확보와 오류도 계획 분모에 포함한다. 힘과 자세 오차는 양쪽에 측정값이 있는 사례끼리 비교한다. 성공 여부는 기존과 같이 마지막 0.4초 동안 물체를 8 cm 이상 들고 지지하는 조건으로 판정한다. 3·5·8 cm 도달은 별도 지표다.

| CSV 필드 | 뜻 |
|---|---|
| `fit_max_mm`, `gap_abs_mm` | 계획된 닫힘 자세에서 손끝의 최대 목표 위치 오차와 패드의 최대 절대 간격. 실제 시뮬레이션 중 관통 깊이와 구별한다. |
| `missing_pre` | 인양 전에 한 번도 0.05 N에 도달하지 못한 패드가 하나 이상 있는지 검사한다. 손가락마다 독립적으로 측정한다. |
| `pre_pair` | 인양 직전 프레임에 두 집게 또는 엄지와 다른 한 손가락 이상이 각각 0.05 N에 도달했는지 기록한다. |
| `target_ratio`, `up_ratio`, `table_ratio` | 인양 개시 100~200 ms 구간의 목표 수직력, 손의 실제 수직력, 테이블 지지력 평균을 물체 무게로 나눈 값이다. |
| `weak_up` | 같은 구간에서 손의 수직력이 무게의 절반 미만인지를 나타낸다. |

접촉 및 초기 지지 지표는 원인 분석용이다. 모든 손끝의 동시 접촉 여부로 인양을 중단하거나 성공 여부를 바꾸지 않는다.

### 로봇손 초기 접촉 보정

전체 1,336건 중 DOT 인양에 569건이 성공했다. 이 중 J의 로봇손 인양은 327건 성공, 242건 실패했다. K는 J에서 실패한 242건(2지 41건, 3지 55건, 4지 55건, 5지 91건)을 대상으로 한다. 이 가운데 148건에는 인양 전에 한 번도 법선력이 0.05 N에 도달하지 않은 손끝이 있다. 나머지 94건을 함께 보면 보정 후 새로 접촉이 누락되는 사례도 확인할 수 있다.

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh contact --plan
bash run_gpu.sh contact --workers 6
```

이미 저장한 `runs/contact_ik_J`의 물체 질량, 충돌 형상, IK 자세, DOT 위치와 물체 좌표계의 힘 기록을 읽어 CPU에서 손 동작만 재생한다. `--plan`은 입력과 판정만 검사한다. 진행 상황은 `bash run_gpu.sh contact --status`로 확인한다. 중단되면 `bash run_gpu.sh contact --resume --workers 6`으로 미완료 및 오류 사례를 재개한다.

초기 접촉 누락이 있었던 148건으로 범위를 좁힐 때는 다음 명령을 사용한다. 242건 전체 실행에도 이 그룹의 결과가 따로 집계되므로 두 명령을 모두 실행할 필요는 없다.

```bash
bash run_gpu.sh contact --scope missing --workers 6
```

이 경우 조회와 재개에도 `--scope missing`을 붙인다. 특정 영상이나 손을 고를 때는 `--cases`, `--fingers`와 별도 `--output`을 사용한다.

#### 보정 원리

계획 자세에서 패드가 닿아도 물체가 자리 잡거나 손이 닫히는 동안 물체와 손끝의 상대 위치가 변한다. [K 제어기](experiments/contact_tracking/controller.py)는 시뮬레이터에서 관측한 현재 물체 자세로 원래 DOT의 세계 좌표를 2 ms마다 다시 구한다. 실제 로봇에 적용할 때는 이에 해당하는 물체 자세 추정이 필요하다. 보정 파라미터는 모든 손에 동일하게 적용하는 실험용 초깃값이다.

1. 접근과 압착 중에는 DOT 중심의 이동과 물체 회전을 손목 목표에 반영한다. 최대 이동 40 mm, 최대 회전 15도로 제한하고, 가장 큰 패드 접촉력이 커질수록 갱신 폭을 줄인다. 인양 시작 시 보정값을 고정해 원래 상승 명령을 유지한다.
2. 압착 시작 후 80 ms 동안 각 손끝의 위치 오차와 오차 변화율에 비례한 보정력을 서서히 추가한다. 이득은 100 N/m와 1 N·s/m이며 보정력은 손끝당 최대 1 N이다. 필터링한 패드 법선력이 0.05 N이면 가중치는 절반이 된다. 인양 시작 후 150 ms 동안 보정력을 0까지 줄인다.
3. 기존 힘 제어와 보정력을 합친 뒤 손끝별 명령을 2.5 N으로 제한한다. J의 자세 가중치 0.25, 모터 한계, 인양 시각 및 성공 기준은 유지한다. 접촉이 누락돼도 인양을 계속하고 한 사례당 한 번만 평가한다.

#### 결과 해석

기본 출력은 `runs/contact_tracking_K/comparison.md`와 `comparison.csv`다. `--scope missing`은 `runs/contact_tracking_K_missing`에 저장한다. 손끝 누락 해소와 최종 인양 성공을 따로 비교한다. 분모는 각각 해당 그룹 전체와 선택한 실험 전체다. J의 성공 327건은 재평가하지 않으므로 이번 결과만으로 K의 전체 성공률은 계산할 수 없다.

사례별 `native.npz`에 실시간 목표점(`K_target_world_m`), 손끝 오차(`K_tip_error_world_m`), 합산 전 보정력과 가중치(`K_pos_force_world_n`, `K_pos_weight`), 손목 보정량(`K_wrist_delta_m`, `K_wrist_rotvec`)을 기록한다. 실제 접촉 법선력은 `tip_load_n`에 저장한다.

### 인양 중 접촉 유지와 수직력 보정

조건 K는 J의 로봇손 실패 242건 중 20건을 복구했다. 이 중 19건에서 인양 직후 100~200 ms 동안 양쪽 접촉이 유지됐다. K의 손끝 위치 보정은 인양 시작 150 ms 후 사라진다. 조건 L은 인양과 유지 단계에서도 보정을 계속하면 접촉 유지와 인양 성능이 개선되는지 평가한다. 세 보정 항을 함께 적용하므로 각각의 기여도는 별도 실험이 필요하다.

#### 실행

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh support --plan
bash run_gpu.sh support --workers 6
```

기본 대상은 J 실패 242건이다. K에서 성공한 20건의 유지와 여전히 실패한 222건의 복구를 따로 비교한다. 처음부터 K 실패 222건만 보려면 첫 실행에 `--scope remaining`을 붙인다. 전체 569건을 바로 평가하려면 첫 실행에 `--scope all`을 붙인다. 각 조건은 사례마다 한 번만 재생한다. K 기록은 비교와 대상 선택에만 사용한다.

| 작업 | 명령 |
|---|---|
| 현재 진행 상황 | `bash run_gpu.sh support --status` |
| 중단한 범위 재개 | `bash run_gpu.sh support --resume --workers 6` |
| 222건에서 242건으로 확장 | `bash run_gpu.sh support --resume --scope failures --workers 6` |
| 569건으로 확장 | `bash run_gpu.sh support --resume --scope all --workers 6` |
| 결과 확인 | `cat runs/lift_support_L/comparison.md` |

재개 시 입력, 코드, 설정과 기존 결과 파일을 검증한다. 범위를 넓히면 완료한 사례는 재사용하고 미처리 및 실행 오류 사례만 계산한다. 기존 판정이 실패여도 계산이 끝난 사례는 그대로 보존한다. `--plan`을 추가하면 실행 없이 대상 수와 재사용 건수를 확인한다. K 기록이 없는 환경에서는 `--j-only`로 J와 L만 비교할 수 있다. 사용자 지정 대상은 `--cases`, `--fingers`와 별도 `--output`을 사용한다.

#### 제어 방식

[L 제어기](experiments/lift_support/controller.py)는 K와 같은 접근 및 압착을 거친다. J의 저장된 IK, 물체 질량과 형상, DOT 힘 기록, 2 ms 제어 주기, 8회 물리 세부 스텝과 최종 성공 기준을 유지한다. CPU에서 로봇손만 재생한다.

1. 인양 시작 시점의 DOT 중심과 물체 방향을 저장한다. 이후 물체가 움직인 만큼 손목의 수평 위치와 회전 목표를 제한된 속도로 갱신한다. 수직 보정량은 인양 시작 값으로 고정해 원래 상승 경로를 유지한다.
2. 인양 중에도 각 손끝이 물체 표면의 지정된 DOT를 향하도록 위치 보정을 계속한다. 필터링한 접촉 법선력이 0.05 N이면 위치 보정 가중치는 절반이며 더 눌리면 가중치가 줄어든다.
3. 물체에 전달한 손의 실제 수직 합력을 시정수 25 ms로 필터링한다. 무게에 비해 부족한 힘의 50%를 최대 물체 무게의 절반까지 보정하도록 요청한다. 인양 시작 후 80 ms 동안 점차 적용한다. 현재 접촉 중인 패드에 `1 − 위치 보정 가중치`에 비례해 배분하며, 접촉이 약하면 총량도 줄인다.

수직 보정 요청은 손끝당 최대 0.5 N, 위치와 수직 보정의 합은 최대 1 N, 기존 힘 제어까지 합한 손끝 명령은 최대 2.5 N이다. 보정은 관절 토크를 통해 적용한다. 시뮬레이터에서 물체의 현재 자세와 접촉력을 읽는다. 모든 손에 같은 실험용 계수를 사용한다.

#### 결과 읽기

`runs/lift_support_L/comparison.md`와 `comparison.csv`에서 기존 성공 유지, 신규 성공, 기존 성공 후 실패를 확인한다. 초기 양쪽 접촉은 인양 시작 100~200 ms 동안 양쪽 집게 또는 엄지와 다른 한 손끝 이상이 각각 0.05 N을 충족했는지 측정한다. 이 지표가 인양 시작과 성공 판정을 바꾸지 않는다. K 결과가 없는 사례의 K 열은 비워 둔다. 전체 569건 판정 후에만 1,336건 기준의 두 단계 성공률을 계산한다.

사례별 `native.npz`에 손목 보정량(`L_wrist_delta_m`, `L_wrist_rotvec`), 손끝 위치 보정(`L_pos_force_world_n`), 수직력 관측값의 필터 출력(`L_filtered_up_n`), 손끝별 수직 보정 요청(`L_support_z_n`)과 합산 보정 명령(`L_correction_world_n`)을 기록한다. 물체에 전달된 실제 힘은 `hand_force_world_n`에서 확인한다.

### 손목 회전에 따른 DOT 중심 높이 보정

J의 로봇손 인양 실패 242건에서 K는 20건, L은 17건을 복구했다. K 성공 후 L에서 실패한 13건의 최종 DOT 중심 상승량 중앙값은 L에서 5.30 cm였다. 손목을 회전하면 손목과 접촉점 사이 거리 때문에 접촉점의 높이도 달라진다. M은 L의 손목 회전이 만들어 내는 수직 변위를 보상했을 때 실제 물체가 목표 높이를 더 잘 따라가는지 평가한다.

#### 실행과 재개

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh pivot --plan
bash run_gpu.sh pivot --workers 6
```

기본 실행은 242건이다. 먼저 13건만 살펴보려면 첫 실행에 `--scope regressions`를 붙인다. 같은 결과 폴더에서 `bash run_gpu.sh pivot --resume --scope failures --workers 6`으로 242건까지 확장할 수 있다. 검증이 끝난 사례는 다시 계산하지 않는다.

| 작업 | 명령 |
|---|---|
| 진행 확인 | `bash run_gpu.sh pivot --status` |
| 중단한 범위 재개 | `bash run_gpu.sh pivot --resume --workers 6` |
| 결과 확인 | `cat runs/dot_pivot_M/comparison.md` |

입력은 `runs/lift_support_L`의 비교 기록과 여기 연결된 J의 원본 장면, IK, DOT 힘과 궤적이다. CPU에서 M의 손 동작만 재생한다. L과 같은 물체 질량, 접촉력 제어, 회전과 수평 이동 제어, 모터 제한, 인양 시점 및 최종 성공 기준을 사용한다. K와 L의 성공 여부는 대상 선택과 집계에만 사용한다.

#### 수직 보정량

인양 시작 시 물체에 고정된 DOT들의 중심을 구하고, 이 중심에서 손목 목표까지의 벡터를 세계 좌표계에서 `a`로 저장한다. 인양과 유지 중 손목 목표 회전의 시작 시점 대비 변화량을 `Q(t)`로 두면 [M 제어기](experiments/dot_pivot/controller.py)의 손목 목표 높이는 다음과 같다.

```text
Δz(t) = [Q(t) a − a]z
z_M(t) = z_L(t) + Δz(t)
```

회전으로 DOT 중심이 내려가면 손목 목표를 올리고, 올라가면 내린다. 매 시점에 시작 자세를 기준으로 계산하므로 보정값을 누적하지 않는다. 물체가 미끄러져 내려가는 양을 손목 목표에 더하지 않는다. 이 식은 강체로 연결된 경우의 목표 높이를 보전한다. 실제 물체의 움직임은 접촉과 미끄러짐에 따라 달라진다.

L의 회전각과 각속도 제한을 거친 회전을 사용하며, 추가 수직 보정량에는 별도 상한을 두지 않았다. 저장된 L의 회전을 고정한 채 수식만 대입하면 최대 절대 보정량은 13.66 cm이고 15/242건은 손목 목표가 인양 시작점보다 0.5 cm 넘게 낮아진다. 이 수치는 시뮬레이션 전의 기하 계산이다. 실제 M의 보정량과 하강 여부는 실행 결과에서 확인한다.

#### 결과 해석

`runs/dot_pivot_M/comparison.md`와 `comparison.csv`에는 K 성공 후 L에서 실패한 13건의 복구, L에서 새로 성공한 10건의 유지, 손별 성공 건수가 나온다. J에서 성공한 327건은 대상에서 빠지므로 M의 전체 성공률을 추정할 때는 주의한다.

- `center_end_cm`, `center_error_cm`, `center_rmse_cm`은 물체에 고정된 DOT 중심의 최종 상승량, 최종 오차(실제 − 목표), 인양 및 유지 중 궤적 오차의 제곱평균제곱근이다.
- `pivot_end_cm`, `pivot_peak_cm`, `pivot_speed_m_s`는 손목의 최종 수직 보정량, 최대 절대 보정량, 최대 보정 속도다. `wrist_min_cm`은 인양 시작점을 기준으로 한 손목 목표의 최저 높이다.
- 각 `native.npz`의 `M_pivot_z_m`은 추가 보정량, `M_wrist_delta_m`은 이를 포함한 전체 손목 보정량이다. 실제 인양 성공은 기존과 같이 물체 최하점의 높이와 지지 상태로 판정한다.

### 실제 접촉에 따른 힘 재분배

J·K·L·M에서 모두 1 mm도 올라가지 못한 140건을 먼저 분석한다. M의 인양 개시 100~200 ms에 접촉 법선력이 0.000001 N 이하인 패드에 대응하는 DOT의 목표 힘 비중은 이 집단에서 중앙값 65.5%였다. N에서는 압착부터 유지까지 실제 접촉한 패드가 물체에 전달할 힘을 매 제어 시점에 다시 계산한다.

#### 실행

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh allocate --scope common --plan
bash run_gpu.sh allocate --scope common --workers 6
```

기본 입력은 `runs/dot_pivot_M`의 J 실패 242건과 여기에 연결된 J 장면 및 DOT 기록이다. `--plan`은 파일과 판정을 검증하고 대상 건수를 출력한다. 처음부터 242건을 실행하려면 첫 실행에서 `--scope common`을 생략한다. 공통 실패 140건을 먼저 실행했다면 아래의 확장 명령으로 검증된 결과를 재사용한다.

| 작업 | 명령 |
|---|---|
| 진행 상황 확인 | `bash run_gpu.sh allocate --status` |
| 현재 범위 재개 | `bash run_gpu.sh allocate --resume --workers 6` |
| J 실패 242건으로 확장 | `bash run_gpu.sh allocate --resume --scope failures --workers 6` |
| 결과표 | `cat runs/contact_allocation_N/comparison.md` |

#### 제어와 제약

1. J의 물체별 질량, 형상, 초기 IK와 DOT 힘·토크 기록, M의 손목 회전 및 높이 보정, 손가락 자세 가중치 0.25를 유지한다. 로봇손만 CPU에서 재생한다. 손가락 수별 계수 조정이나 추가 학습은 없다.
2. [접촉 제어기](experiments/contact_allocation/controller.py)는 압착, 인양, 유지 단계에서 2 ms마다 MuJoCo 패드와 물체 사이의 법선력, 접촉점, 법선 방향, 마찰계수를 읽는다. 한 패드의 접촉점이 여러 개이면 법선력으로 위치와 법선을 가중 평균하고 가장 작은 접선 마찰계수를 사용한다. 접촉 법선력이 0.000001 N을 넘고 유효한 법선이 있는 패드만 힘 배분에 참여한다. 0.05 N 기준은 기존 접촉 유지 평가에 사용한다.
3. 비접촉 패드는 물체를 따라 움직이는 자기 DOT로 접근한다. 자세 유지와 접근에 필요한 모터 출력을 먼저 확보한 뒤, 남은 출력 범위에서 실제 접촉 패드에 힘을 배분한다. 접촉 가능한 패드가 없으면 배분 합력은 0이며 접근과 자세 제어는 계속된다. 모든 손끝의 동시 접촉을 요구하지 않는다.
4. [최적화 코드](experiments/contact_allocation/solver.py)는 DOT 전체의 합력과 질량중심 기준 합토크 오차를 줄인다. 접촉점별 힘을 `f`, 질량중심에서 접촉점까지의 벡터를 `r`로 두고 다음 목적함수를 사용한다.

```text
‖Σf − F_DOT‖² + ‖Σ(r × f) − τ_DOT‖² / ℓ²
+ 0.10 Σ‖f − f_prior‖² + 0.02 Σ‖f − f_previous‖²
```

길이 ℓ은 질량중심에서 각 DOT까지 거리의 제곱평균제곱근이며 하한은 15 mm다. `f_prior`는 접촉 패드에서 M 제어기로 계산한 힘의 기준값이다. 계수는 모든 손에 공통으로 적용한 실험용 초깃값이다. 마찰 원뿔을 8면으로 근사하고, 압축 방향의 힘과 손끝당 2.5 N 이내의 합성 힘을 허용한다. 접촉점의 자코비안과 손의 구동 구조를 반영해 모터 출력 상한과 하한을 함께 적용한다. 2지는 하나의 연결 구동계를 반영한다. 목표를 정확히 실현할 수 없어도 오차를 남긴 채 인양을 진행한다. 수치 계산 오류는 해당 사례의 오류로 남긴다.

#### 결과 해석

`comparison.md`와 `comparison.csv`에 M 성공 유지, M 실패 복구, 1 mm 미만 및 3·5·8 cm 도달, 초기 수직력과 물체 지지 부족을 집계한다. 인양 성공은 기존의 물체 최하점과 지지 조건으로 판정한다. 공통 실패 사례의 복구율은 전체 1,336건에서의 성공률과 구별한다.

- `target_ratio`, `planned_up_ratio`, `pad_up_ratio`, `up_ratio`는 인양 시작 100~200 ms의 DOT 목표, N 배분, 손끝 실측, 손 전체 실측 수직력을 물체 무게로 나눈 값이다.
- `unloaded_target_share`는 원래 DOT 목표 힘 벡터 크기를 합산했을 때 비접촉 패드에 대응하는 비중이다. `no_pad_fraction`은 접촉한 패드가 없는 시간 비율이다.
- `planned_force_error_n`, `planned_moment_error_nm`은 목표와 배분 사이의 오차다. `realized_force_error_n`, `realized_moment_error_nm`은 목표와 실측 사이의 오차다. 각 표본의 벡터 차이 크기를 같은 구간에서 평균한다.
- `native.npz`의 `N_allocated_world_n`은 접촉 패드에 배분한 힘, `N_seek_world_n`은 비접촉 패드의 위치 제어 명령이다. `N_wrench`는 배분 합력과 합토크를 저장한다. 시점 i의 `N_base_effort`와 `N_contact_effort` 합은 다음 표본 i+1의 `actuator_effort`와 대응한다. `base_limited_frames`는 자세 및 접근 출력이 사전에 제한된 프레임 수다. `tip_clipped`는 배분 전 기준 힘이 손끝 상한을 넘은 횟수다.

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
