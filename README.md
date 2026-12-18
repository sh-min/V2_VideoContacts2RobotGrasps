# Video Contacts to Robot Grasps

사람의 파지 영상에서 손가락 수에 맞는 접촉점(DOT)을 생성하고, MuJoCo에서 DOT 인양과 로봇손 전이를 평가한다.

## 실험 현황 · 2026-12-18

[표면 DOT 실험 결과와 재현 방법](benchmarks/surface_lift/README.md) · [명령 거리별 판정](benchmarks/surface_lift/distance.csv) · [접근 경로와 후보 선별](benchmarks/surface_lift/approach.csv) · [계획·실측 접촉력](benchmarks/surface_lift/limits.csv)

HRDexDB의 질량 공개 물체 75종, 시연 334개와 손 4종을 조합한 **1,336건**을 평가했다.
전체 거리 비교에서 DOT에 15 cm 상승을 명령한 Q15가 물체 최하단 8 cm 유지와 접촉 조건을 가장 많이 충족했다.

| 실험 | 판정 | 성공/대상 |
|---|---|---:|
| [공통 손목에서 표면 탐색 G](experiments/surface_workspace/README.md) | 닫힌 손의 접촉과 충돌 검사 | 1,281/1,336 (95.9%) |
| [G의 DOT 인양](experiments/surface_lift/README.md) | 8 cm 유지와 접촉 조건 | 415/1,336 (31.1%) |
| [G의 로봇손 전이](experiments/surface_lift/README.md) | DOT 인양 후 손으로도 물체를 들어 유지 | 352/415 (84.8%), 전체 352/1,336 (26.3%) |
| [물체 안착 후 힘 재계획 Q](experiments/settle_first/README.md) | DOT 10 cm 명령, 엄격 8 cm 성공 | 664/1,336 (49.7%) |
| [상승 거리 비교 Q15](experiments/lift_distance/README.md) | DOT 15 cm 명령, 엄격 8 cm 성공 | **734/1,336 (54.9%)** |

G에서 로봇손의 동작 유효성과 관통 검사까지 적용한 엄격 손 성공은 0/1,336건이다.
Q15에서는 DOT 인양을 평가했다. 성공 734건 중 663건이 닫힌 손 자세 검사도 통과했으며, 로봇손 인양은 별도 검증이 필요하다.

### 선택한 사례에서의 후속 비교

| 실험 | 대상 선정 | 엄격 8 cm 성공 |
|---|---|---:|
| [접근 경로 검증 D](experiments/approach_dots/README.md) | Q15에서 8 cm 미도달 254건과 성공 129건 | 116/383 (30.3%) |
| [후보 선별 E](experiments/physical_shortlist/README.md) | D에서 상승 후 8 cm 미도달 | 17/162 (10.5%) |
| [힘 계획 한도 비교](experiments/qp_limits/README.md) | E에서 상승 후 8 cm 미도달 | 상한만 변경 10/119 (8.4%), 계획 마찰계수도 변경 11/119 (9.2%) |

마지막 비교에서 네 조건을 각각 119건에 적용했다. 기존 성공 사례의 유지 여부는 측정하지 않았으므로 위 복구 건수를 전체 성공 건수에 합산하지 않는다.
원본 데이터 없이 `python3 -B benchmarks/surface_lift/verify.py`로 CSV와 각 단계의 대상 선정을 검산할 수 있다.

## 이전 인양·배치 실험 · 2026-12-17

[손별 결과와 실험별 분모](benchmarks/contact_studies/README.md) · [인양 판정 CSV](benchmarks/contact_studies/lift.csv) · [도달 가능성 판정 CSV](benchmarks/contact_studies/placement.csv) · [연구 기록](TODO.md)

HRDexDB에서 질량이 공개된 물체 75종의 시연 334개에 2·3·4·5지를 적용했다.
아래 표는 시연과 손을 한 쌍으로 집계한다. **인양과 정적 배치는 조건 문자를 별도로 사용한다.**

| 실험 | 대상 | 결과 |
|---|---|---:|
| 인양 I · 원본 메시와 정밀 CoACD | 전체에서 DOT 인양 성공 | 569/1,336 (42.6%) |
| 인양 J · 손 자세와 접근 경로 보정 | I의 DOT 인양 성공 중 로봇손도 성공 | 327/569 (57.5%) |
| 인양 I → J | 전체에서 두 단계 모두 성공 | 327/1,336 (24.5%) |
| 정적 배치 A · 기존 DOT 고정 | 초기 자세 7개 중 하나 이상 통과 | 449/1,336 (33.6%) |
| 정적 배치 B · DOT 재생성 | 모든 손가락의 접촉 조건과 충돌 검사 통과 | 972/1,336 (72.8%) |
| 정적 배치 F · 손가락별 도달 범위로 IK 초기화 | B 실패군에서 배치 성공 | 116/364 (31.9%) |

[F·G 전체 비교](benchmarks/surface_lift/README.md)에서 F는 B 성공 972건 중 965건을 유지했고 G는 963건을 유지했다.
B 실패 364건 중 F는 116건, G는 318건을 복구했다.

| 실행 안내 | 내용 |
|---|---|
| [인양 C~I와 로봇손 전이 J~N](GPU_LIFT.md) | 질량과 접촉력 최적화, 압착력 유지, 감쇠, 메시와 손 제어 비교 |
| [고정 DOT 검사 A](experiments/dot_reachability/study.py) · [DOT 재생성 B](experiments/reachable_dots/README.md) | 공통 손목에서 패드 위치와 법선, 관절 범위, 충돌 검사 |
| [표면 투영 C](experiments/projected_dots/README.md) · [초기 자세와 IK 계산량 C~F](experiments/workspace_dots/README.md) | B 실패 364건에서 손끝 관통과 초기 자세의 영향 비교 |
| [표면에서 DOT을 생성하는 G와 F 전체 비교](experiments/surface_workspace/README.md) | 동일한 1,336건에서 두 방법의 성공 유지, 복구, 탈락 집계 |

저장소 루트에서 `python3 -B benchmarks/contact_studies/verify.py`를 실행하면 원본 데이터 없이 완료된 결과를 검산할 수 있다.

## 기존 1단계와 인양 질량 비교

[인양 결과와 사례별 CSV](benchmarks/gpu_lift/README.md) · [GPU 실행 환경과 명령](GPU_LIFT.md) · [1단계 입력 준비](DOT_STAGE1.md)

**1단계 DOT 생성은 1,624/1,624건 성공했다.** 정적 평형, DOT 인양, 로봇손 인양은 각각 별도로 평가한다. 아래 실험은 `dot-stage1-v1`에서 Position 보정을 거친 접촉점과 초기 영상 자세를 고정했다. 손가락 수는 2·3·4·5지이며 각 칸의 분모는 해당 조건의 전체 대상 수다.

| 실험 조건 | 정적 평형 | DOT 인양 | 로봇손 인양 |
|---|---:|---:|---:|
| 94종 전체 · 120 g 고정 | 903/1,624 | 502/1,624 | 374/1,624 |
| 질량이 공개된 75종 · 120 g 고정 | 768/1,336 | 431/1,336 | 311/1,336 |
| 같은 75종 · HRDexDB 물체별 질량 | 741/1,336 | 398/1,336 | 299/1,336 |

질량의 영향은 아래 두 행을 비교한다. 75종의 같은 시연과 손을 사용했고 [질량이 없는 19종](benchmarks/hrdexdb_mass/missing.csv)은 두 행에서 제외했다. 물체별 질량은 물리 시뮬레이션과 하중 계산에 제공했다. GPU 오류는 전체 120 g 실험 6건, 그중 75종에서 4건, 물체별 질량 실험에서 1건이다.

저장소만 있으면 다음 명령으로 결과를 검산할 수 있다. 물리 실험을 재현하려면 [GPU 실행 안내](GPU_LIFT.md)의 로컬 입력과 모델을 별도로 준비한다.

```bash
python3 -B benchmarks/dot_stage1_v1/verify.py
python3 -B benchmarks/gpu_lift/verify.py
```

## 초기 DOT 생성과 충돌 형상 비교

연구의 기준점은 **KP가 선택한 초기 DOT**이다. 위치 보정과 정적 평형 평가는 별도로 비교한다. [Convex Hull A∼D 실험](HULL_ABCD.md)은 영상 자세를 고정하고 단일 Hull, 원본 메시 법선과 두 종류의 CoACD 충돌 형상을 비교한다. 기본 범위는 합력 방향 실패 207건이다. 전체 1,624건은 `--scope all`로 지정한다.

```bash
bash run_compare.sh hull_abcd --scope focus --plan
bash run_compare.sh hull_abcd --scope focus --workers 4
```

## D 접촉점 위치 보정

[접촉점 위치 실험](CONTACT_POSITION.md)은 정밀 CoACD와 원본 메시 법선을 쓰는 D에서 초기 접촉점을 고정한 뒤 같은 시연과 손에서 보정 전후를 비교한다. 전체 1,624쌍의 결과는 `runs/contact_position_all`에 별도로 저장한다.

```bash
bash run_compare.sh contact_position --plan
bash run_compare.sh contact_position --workers 4
```

## 기존 1단계 기록 · `dot-stage1-v1`

아래 표는 Position 보정을 거친 결과다. 같은 실행에서 보정 전 초기 DOT 생성은 1,624/1,624건, 정적 평형은 726/1,624건이었다.

**HaCO D_surface + Position**으로 HRDexDB 물체 94종의 시연 406개에서 네 손에 필요한 DOT 5,684개를 생성했다. 영상 속 물체 방향과 수평 위치를 유지하고 높이만 탁자에 맞춘다. 손가락별 관측을 영상 전체에서 모아 하나의 후보 목록을 평가한다. 이 단계에서는 물체가 정지하기를 기다리지 않는다.

| 로봇손 | 최종 DOT 생성 | 정적 평형 |
|---|---:|---:|
| Robotiq 2F-85 | 406/406 (100.0%) | 0/406 (0.0%) |
| Wonik Allegro Hand V5 3F | 406/406 (100.0%) | 298/406 (73.4%) |
| LEAP 4F | 406/406 (100.0%) | 304/406 (74.9%) |
| Shadow 5F | 406/406 (100.0%) | 301/406 (74.1%) |
| **전체** | **1,624/1,624 (100.0%)** | **903/1,624 (55.6%)** |

생성 성공은 영상 기준 자세에서 필요한 개수의 DOT이 물체·탁자 간섭 검사와 DOT 간격 검사를 통과했다는 뜻이다. 정적 평형을 만족하지 않아도 저장한다. 이 DOT의 [2단계 인양 결과](benchmarks/gpu_lift/README.md)는 정착 여부와 물체 질량에 따라 나눠 집계했다.

[실행 및 입력 준비](DOT_STAGE1.md) · [기준 결과와 검증 방법](benchmarks/dot_stage1_v1/report.md) · [사례별 CSV](benchmarks/dot_stage1_v1/summary.csv) · [이전 실험 정리](benchmarks/history/report.md) · [연구 기록](TODO.md)

기존 HRDexDB 배치와 KP 체크포인트가 있는 환경에서 새 경로에 재현한다.

```bash
bash run_compare.sh dot_stage1 --plan
bash run_compare.sh dot_stage1 --workers 4 --output runs/dot_stage1_reproduction
```

## 이전 기준 · `d-surface-v1`

아래 실험은 물체 정착 후에 DOT을 선정한 결과다. 이후의 Position 실험과 현재 1단계는 [비교표](benchmarks/history/report.md)에 따로 표시했다.

HRDexDB 물체 94종, 시연 406개와 로봇손 4종을 조합했다. 물체 초기화 실패 40건도 분모에 포함했다. HaCO 접촉 확률과 거리 정보를 결합하고, 원본 메시 면의 표본 2,048개와 Convex Hull 꼭짓점을 함께 평가한다. 충돌 형상은 단일 Convex Hull이다. KP 가중치를 고정하고 네 손에 공통 α 0.25를 적용했다.

| 방법 | DOT 배치 | 정적 평형 | DOT 인양 | 로봇손 인양 | 지정 접촉 성공 | 엄격 성공 |
|---|---:|---:|---:|---:|---:|---:|
| HACO D | 1,560/1,624 (96.1%) | 620/1,624 (38.2%) | 379/1,624 (23.3%) | 201/1,624 (12.4%) | 54/1,624 (3.3%) | 0/1,624 (0.0%) |
| D_surface | 1,584/1,624 (97.5%) | 708/1,624 (43.6%) | 496/1,624 (30.5%) | 275/1,624 (16.9%) | 66/1,624 (4.1%) | 0/1,624 (0.0%) |

로봇손 인양은 물체를 실제로 들어 유지한 경우를 센다. 모든 손가락의 지정 접촉과 엄격한 유효성은 각각 따로 보고한다. DOT 인양에 성공한 사례 중 로봇손까지 성공한 비율은 275/496 (55.4%)이다.

[손별 결과 및 성공 전환](benchmarks/d_surface_v1/report.md) · [시연별 결과](benchmarks/d_surface_v1/summary.csv) · [실험 설정과 파일 해시](benchmarks/d_surface_v1/config.json)

기존 `runs/full_alpha`, `runs/attention_full`의 체크포인트, `runs/recovery_abcd_all_full`과 HRDexDB 원본이 준비된 환경에서 아래 명령으로 재현한다. 데이터셋, 모델, 개별 시뮬레이션 기록은 Git에 포함하지 않는다. 결과 보존을 위해 새 출력 폴더를 지정한다.

```bash
bash run_compare.sh surface_batch --plan
bash run_compare.sh surface_batch --workers 4 --output runs/d_surface_reproduction
```

저장된 CSV는 로컬 실행 경로 열을 생략했다. 설정의 경로는 프로젝트 기준이며 실행 재개에는 원래 실행 폴더의 설정을 사용한다.

접촉점은 손가락을 안내한다. 손가락이 물체에 닿으면 실제 지문면이 닿은 위치에서 힘을 제어한다. 손목은 미리 계산한 파지 자세 근처에서 출발하며, 벌린 손가락을 닫고 물체를 들어 올린다. 카메라에서 본 전체 팔 동작을 재현하는 실험과는 범위가 다르다.

## 접촉 후보와 물체 정착을 분리하는 A·B·C 실험

[초기화 실험 안내](INITIALIZATION.md)에 충돌 형상별 비교 조건을 정리했다. 아래 명령은 각 충돌 형상에서 기존 DOT 배치에 실패한 시연만 골라 접촉 후보, 물체 정착, 최종 DOT 배치와 정적 평형까지 확인한다.

```bash
bash run_compare.sh init_abc --failed-only --targets-only --workers 4
```

## D_surface 기준의 네 가지 후속 실험

[실험 설계와 지표](EXPERIMENTS.md)에 개별 명령, 파라미터와 판정 기준을 정리했다. 원래 실행 폴더 `runs/haco_d_surface_all_full`을 읽고 별도 폴더에 저장한다.

```bash
bash run_compare.sh experiments --plan
bash run_compare.sh experiments --workers 4
```

## V2에서 세 시연과 네 손 비교하기

저장된 HRDexDB의 사과 0번, 레몬 1번, 선인장 1번을 사용한다. 각 영상에서 나온 물체 메시, 탁자에 정착한 자세, MANO와 HaCO의 접촉 기록은 네 손에 공통이다. 실험 폴더는 실행할 때마다 새로 만들어진다.

```bash
cd /media/robin/shMin/IROS2027
bash run_compare.sh plan
bash run_compare.sh
```

- `plan`은 입력, 손 자세, 초기 충돌과 DOT 배치를 점검한다. 인양 성공 여부는 판정하지 않는다.
- `bash run_compare.sh --objects apple --fingers 3`으로 사과 한 건만 실행할 수 있다. 물체 이름은 `apple lemon cactus2`, 손은 `2 3 4 5` 중에서 선택한다.
- `--no-video`는 동영상 인코딩을 생략한다. 영상에는 EGL과 FFmpeg의 libx264, drawtext가 필요하다. `--output`은 아직 없는 폴더를 지정할 때 사용한다.
- 기본 경로는 `runs/compare_*/`이다. 터미널에 출력한 `index.html`을 브라우저에서 열면 왼쪽 DOT, 오른쪽 로봇 손과 상향력 그래프를 볼 수 있다. `summary.csv`는 조건별 한 행이고, `native.npz`에는 시간별 자세, 손가락별 목표·실측 힘, 물체 질량중심 기준 토크, 손끝 하중과 DOT 시점 번호가 있다. 겹침과 관절 제약을 확인할 때는 `native.json`의 `max_overlap_mm`와 `assigned_contact_evaluation`도 함께 본다.

### 비교 범위

| 손 | 모델 | 사람 손가락 대응 순서 |
|---|---|---|
| 2지 | Robotiq 2F-85 | 엄지, 검지 |
| 3지 | Wonik Allegro Hand V5 3F | 검지, 중지, 엄지 |
| 4지 | LEAP Hand | 검지, 중지, 약지, 엄지 |
| 5지 | Shadow Hand | 검지, 중지, 약지, 소지, 엄지 |

이 비교는 접촉 기록에서 시작하는 근접 파지 실험이다. 원본 영상의 전체 접근 궤적이나 Net1·Net2 추론은 재실행하지 않는다. 사람의 접촉 영역과 가까운 물체 표면 후보 중 간격과 법선 균형을 고려해 손마다 접촉점을 고른다. 2·3지는 법선 모멘트와 높이 차이도 반영한다. 같은 손목 아래에서 관절 범위와 충돌을 고려해 닫힌 자세를 맞추고 손을 벌린다. `fit_max_mm`는 닫힌 자세에서 패드 기준점과 목표 사이 거리의 최댓값이다.

DOT은 목표 위치에서 시작한다. 정적 힘 균형을 이용한 후보와 정해진 힘 조합을 최대 다섯 번 시도하며 첫 성공에서 멈춘다. 로봇 손은 파지 자세 근처에서 0.6초 동안 닫힌다. 이때 DOT 영상은 잠시 멈춘다. 조임부터 두 시계를 동기화하고, 접촉력 오차를 PI 제어로 보정해 접촉점 자코비안과 각 손의 구동기 구조에 따라 관절 명령을 계산한다. 물체에 직접 외력을 가하지 않는다. 합력과 토크는 측정 지표다. 손가락별 힘을 재분배하는 최적화는 포함하지 않는다.

- `reference=dot_success`만 성공한 DOT의 힘 전달 평가에 사용한다. `failed_dot_diagnostic`은 실패한 인양 기록, `command_only_diagnostic`은 DOT이 인양을 시작하지 못해 법선 명령만 쓴 진단이다.
- `physical_success`는 탁자 지지가 사라지고 손이 물체 무게의 절반 이상을 지지하며 상승량과 바닥 여유가 각각 8cm 이상인 상태를 마지막 0.4초 이상 유지한 경우다. 손이 탁자에 기대면 해당 시간은 제외한다. `paired_success`는 DOT과 손이 함께 성공했을 때, `strict_success`는 손의 물리 인양과 제약·비관통 조건까지 충족했을 때 참이다.
- `dot_up_n`은 DOT 실험의 월드 상향력, `target_up_n`은 그 힘을 손 실험의 물체 방향에 맞춰 회전한 후의 상향력, `hand_up_n`은 손 전체가 실제 전달한 상향력이다. 모두 인양 구간 평균이다. `force_rmse_n`과 `moment_rmse_nm`은 자세를 보정한 목표 합력과 토크에 대한 오차다. `all_pad_fraction`은 같은 구간에서 모든 패드에 각각 0.05 N 이상 하중이 걸린 시점의 비율이다.

### 직접 토크 제어 비교

```bash
bash run_compare.sh torque --substeps 8 4 16 1 2
```

기본 입력은 로컬의 `runs/timestep_check/inputs`다. 이전 실험이 없는 환경에서는 `bash run_compare.sh --no-video --output runs/paired_input`으로 입력을 만든 뒤 `bash run_compare.sh torque --source runs/paired_input`을 실행한다. `--objects lemon cactus2 --fingers 3`으로 대상을 줄일 수 있다. 결과는 새 `runs/torque_*/` 폴더의 `summary.csv`, `summary.json`, 각 조건의 `metrics.json`과 `native.npz`에 저장한다.

- 2ms마다 제어·관측한다. 기본 `--substeps 8 4 16`은 물리 간격 0.25, 0.5, 0.125ms를 뜻한다. 동일한 DOT 기록과 초기 자세를 사용하며 접근 궤적이 일치하는지 검사한다. LEAP 손 내부 접촉 시정수는 4ms, 손과 물체·테이블 사이는 4.05ms로 고정한다.
- `position`은 기존 위치 제어다. `torque`는 조임 시작부터 기존 힘 PI 보정을 거친 접촉력을 자코비안 전치와 구동 전달 구조로 변환한다. 각 구동기의 출력 범위로 제한한 토크를 단위 이득, 영 바이어스 모터에 직접 명령한다. `impedance`는 여기에 원래 자세를 유지하는 비례·감쇠 토크를 더한 뒤 합산값을 제한한다. 손가락 외부 토크와 물체 외력은 사용하지 않는다. 세 조건 모두 기존 손목 이동 제어와 모델의 중력 보상을 유지한다.
- 2·3·5지는 모델의 구동기 한계를 사용한다. 3지의 ±1 N·m는 시뮬레이션 가정이다. 한계가 없는 LEAP 구동기는 [부품 목록](https://v1.leaphand.com/parts)에 든 모터 중 [XL330-M288의 5V 정지 토크](https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/)에서 가져온 ±0.52 N·m를 모든 조건의 가정으로 쓴다. `--leap-cap`으로 바꿀 수 있다. 실제 장비의 연속 출력과 토크 제어 지원 여부는 검증하지 않았다.
- `motor_enabled`가 참인 시점의 `motor_request`와 `motor_command`는 직전 제어 구간의 제한 전후 토크다. `actuator_effort`는 구동기 출력을 담고 있다. 2지는 하나의 연동 구동기, 5지의 일부 관절은 힘줄 단위다. `lift_tip_rmse_n`은 인양 중 시간과 손끝에 대해 평균한 3차원 힘 오차의 제곱평균제곱근이다. 물리 인양 판정과 손끝 힘 재현 오차를 함께 확인한다.

### 자세 토크 가중치 실험

```bash
cd /media/robin/shMin/IROS2027
bash run_compare.sh torque --substeps 8 --workers 6 --alphas 0 0.05 0.1 0.25 0.5 0.75 1
```

`--alphas`만 붙여도 위 일곱 값을 사용한다. 옵션을 생략하면 기존 세 방식 비교를 실행한다. `--objects lemon cactus2 --fingers 3`을 추가하면 3지 두 시연만 비교한다. `--substeps 8`은 제어 간격 2ms와 물리 간격 0.25ms를 사용한다. 여러 물리 간격의 결과는 따로 집계한다.

조임부터 구동기별로 `clip(힘 추종 토크 + α × 자세 토크, 출력 하한, 출력 상한)`을 명령한다. α=0은 직접 토크, α=1은 기존 자세 PD를 포함한 토크다. 중간값에서는 원래 위치 서보의 복원과 감쇠를 함께 조절한다. 수동 관절 감쇠, 손목 경로, 접촉력 PI 설정은 바꾸지 않는다. 목표 접촉력은 동일한 DOT 기록에서 가져와 매번 물체의 현재 방향에 맞게 회전한다.

결과는 새 `runs/posture_*/`에 저장한다. 터미널이 출력하는 `index.html`에서 가중치별 성공 수와 오차를 확인한다.

| 파일 | 기록 |
|---|---|
| `alpha.csv` | 물리 간격과 α별 물리 인양 성공률, 엄격 통과 수, 손끝·합력·모멘트 RMSE, 동시 접촉률, 단계별 상쇄율. DOT 성공 조합만 집계하며 손 인양 실패도 포함한다. |
| `summary.csv` | 조건별 최종 높이, 유지 시간, 상쇄율, 모멘트 오차, 출력 제한 발생 횟수와 궤적 경로 |
| `joints.csv` | 조임·인양·유지 구간별 관절 토크의 평균 절댓값, 반대 방향 비율, 평균 상쇄량, 상쇄율과 방향 역전 횟수 |
| `fingers.csv` | 손가락별 목표·실측 힘 크기의 평균, 벡터 RMSE, 접촉률, 첫·마지막 접촉 시각, 접촉 위치 오차와 접선 마찰 사용률 |
| 조건별 `posture.npz` | 각 명령 시점의 구동기·관절별 토크, 손끝 힘, 접촉 위치와 회전 모멘트의 시계열 |

구동기 전달 행렬로 각 토크 항을 관절에 투영한다. 두 항의 부호가 반대인 관절에서 절댓값이 작은 쪽을 상쇄량으로 본다. `cancel_pct`는 구동기 제한을 적용하기 전의 상쇄량 합을 힘 추종 토크 절댓값 합으로 나눈 백분율이다. `opposed_pct`는 힘 추종 토크가 0이 아닌 시점에서 두 항의 부호가 반대였던 비율이다. 분모가 0인 값은 비운다. 접촉 위치 오차와 `friction_usage`는 하중이 0.05 N 이상인 시점의 평균이다. 마찰 사용률은 접선력 성분을 각 마찰계수로 나눈 벡터의 크기를 법선 하중으로 정규화한 값이며 1에 가까우면 접선 마찰 여유가 작다.

`posture.npz`의 `index`는 `native.npz`에서 명령을 계산한 시점이다. 해당 시점의 손끝 측정값과 다음 관측 시점에 확인한 구동기 출력 `applied_effort`를 짝지었다. 마지막 관측에는 새 명령이 없으므로 구간별 진단은 마지막 1개 관측을 제외한다. `force_nm`과 `posture_nm`은 출력 제한 전의 관절별 성분이고 `command_nm`은 제한한 명령을 관절로 투영한 값이다. 구동기가 하나인 2지와 힘줄을 쓰는 5지에서는 모든 관절이 독립적으로 구동되지는 않는다. 상쇄율과 접촉·마찰 지표는 함께 해석한다.

### 전체 HRDexDB 배치에서 손별 고정 가중치 평가

```bash
cd /media/robin/shMin/IROS2027
bash run_compare.sh full --plan
bash run_compare.sh full --workers 6
```

`--plan`은 선택값과 시연 수만 확인한다. 기본 출력은 `runs/full_alpha/`다. 중단 후에는 `bash run_compare.sh full --workers 6 --resume`으로 이어 간다. 손별 `result.json`에 기록된 성공, 실패, 오류는 그대로 두고 아직 기록이 없는 손만 진행한다. 별도 실험은 `--output runs/다른폴더`로 구분한다. 요약은 첫 시연, 이후 20개 시연마다, 종료 시점에 갱신한다. 영상 인코딩은 생략한다.

기본 `--sweep runs/posture_k6lss4oh`의 7개 α 후보에서 DOT 성공 조합에 대해 물리 인양 성공 수가 가장 많은 값을 고른다. 동률이면 평균 손끝 힘 RMSE가 작은 값, 평균 최종 유지 시간이 긴 값, α가 작은 값 순이다. 각 손과 전체에 같은 기준을 적용한다. 이 배치에서는 2·3·4·5지에 각각 0.75, 0, 0, 1을, 공통 설정에 0.25를 사용한다. 선택 결과와 근거는 시작 전에 `config.json`과 `calibration.csv`에 저장한다. 평가 결과에 따라 α를 다시 선택하지 않는다.

기본 `--batch`는 인접한 원본 저장소의 `runs/hrdex_at_contact_hold_rga4772g`다. `batch.json`에서 시연을 중복 없이 읽고 각 시연에 네 손을 적용한다. 이전 실험의 성공 여부는 입력 선정에 쓰지 않는다. 기존 세 시연은 고정된 로컬 입력을 쓴다. 나머지는 정착 자세가 있는 기록을 우선하고 동률이면 경로 순으로 선택한다. 정착 자세가 없는 경우 초기 자세의 물체 바닥을 탁자에 맞춘 뒤 손을 멀리 두고 최대 8초 동안 0.6초 연속 안정 조건으로 정착시킨다. 네 손이 같은 자세를 공유한다. 입력 경로와 해시는 시연별 `source.json`에 남긴다. 접촉 증거가 없는 손가락이 필요하면 해당 손의 목표 선정 실패로 기록한다.

| 분할 | 시연 수 | 용도 |
|---|---:|---|
| `calibration` | 3 | apple/0, lemon/1, cactus2/1에서 선택한 조건의 재현 확인 |
| `seen_object` | 12 | 같은 세 물체의 다른 시연 |
| `unseen` | 391 | α 선정에서 제외한 물체 ID 91개의 일반화 평가 |

시연과 손의 각 조합에서 자세와 DOT을 한 번 준비한다. DOT이 성공하면 같은 접근 경로와 DOT 기록으로 위치 제어, 순수 토크, 전체 자세 보상, 공통 α, 손별 α를 비교한다. 물리 간격은 0.25ms, 제어 간격은 2ms다. 설정이 일치하면 같은 궤적을 공유하므로 방법별 행을 독립 반복 실험으로 세지 않는다.

- `by_hand.csv`에서 `split=unseen`을 먼저 확인한다. `paired_pct`는 계획한 전체 조합, `transfer_pct`는 DOT 성공 조합을 분모로 쓴 물리 인양 성공률이다. `evaluated`는 비교가 완료된 조합 수다. 실행 오류는 성공 수에 포함하지 않으며 `errors`로 구분한다. 힘·모멘트 오차 평균은 손이 놓친 경우를 포함해 비교가 완료된 조합만 쓴다. `strict`는 엄격 통과 수다.
- `shared` 행의 `robot_wins`와 `robot_losses`는 공통 α 대비 손별 α에서 새로 성공하거나 실패한 건수다. `paired.csv`에서 개별 변화를 확인한다. `success_change`가 +1이면 손별 설정에서만 성공했고 −1이면 비교 방식에서만 성공했다.
- `summary.csv`에는 전체 조합과 방법별 결과가 있다. `issues.csv`는 손별 α에서 실패한 경우와 물리 인양에 성공해도 모든 손끝이 동시에 0.05 N 이상 하중을 받은 적이 없는 경우를 모은다. 입력·접촉점·자세·DOT·실행 오류를 구분한다. 손 실패는 조임 중 유효 접촉 없음, 높이 미달, 도달 후 높이 상실, 최종 유지 조건 미달 순으로 분류한다. 이 분류는 관측된 현상이다. 원인을 검토할 때는 `trace` 옆의 `phases.json`, `posture.npz`와 `native.npz`에서 접촉 시점, 마찰 사용률, 힘·토크를 확인한다. 위치 제어는 자세 토크 분해 기록이 없다.

### 별도 실험 · HRDexDB 사람 접촉 정보의 영향

기존 `runs/full_alpha/`를 읽기 전용 기준으로 둔다. 같은 영상 프레임, 물체 메시, 정착 자세, 손가락 대응, DOT 후보 선정 규칙을 사용한다. 아래 두 명령은 독립적으로 실행할 수 있다.

```bash
cd /media/robin/shMin/IROS2027
# 접촉점 생성까지만 비교
bash run_compare.sh ablation --targets-only --workers 6
# 접촉점, IK, DOT 인양, 공통 α 로봇손 인양까지 함께 비교
bash run_compare.sh ablation --workers 6
```

첫 명령은 `runs/ablation_targets/`, 두 번째는 `runs/ablation_contacts/`를 사용한다. 실행 도중 중단되면 같은 명령 뒤에 `--resume`을 추가한다. `--plan`은 새 실험 없이 기존 행 수와 기준 성능만 읽는다. 일부 물체만 먼저 볼 때는 `--objects apple lemon cactus2 --output runs/ablation_example`처럼 별도 경로를 사용한다.

| 조건 | 접촉점 후보의 근거 |
|---|---|
| `haco_geometry` | 기존 결과를 재사용한다. 사람 손의 HaCO 검출 마스크와 기하 접촉 마스크의 교집합이다. |
| `geometry_only` | HaCO 필터만 제거한다. 기존 `geometry.npz`의 `contact_mask`와 `contact_points_object`를 사용한다. 볼록 껍질에 대한 거리와 관통 보정이 반영돼 있다. |
| `hrdex_proximity` | 보정 전 MANO 정점과 물체의 6D 자세를 이용해 프레임별로 물체 좌표계에서 원본 물체 메시의 최근접 정점을 찾는다. 거리가 6 mm 이하인 정점 쌍만 채택한다. |

[HRDexDB의 공식 접촉 히트맵](https://github.com/snuvclab/HRDexDB/tree/main/hrdexdb_contact_heatmaps)은 메시 정점 간 근접도를 계산한다. 이 실험은 손 쪽 거리 계산을 적용한다. 6 mm는 기존 기하 전처리의 접촉 거리와 맞춘 실험 설정이다. 공식 히트맵의 20 mm는 시각화를 위한 거리 클리핑 기본값이다. 사람 접촉 후보는 기하학적 추정치이며 접촉력 실측값으로 해석할 수 없다. 두 추가 조건은 HaCO 마스크를 읽지 않는다. 세 조건에서 실제 DOT을 놓는 후보는 같은 충돌용 볼록 껍질 정점으로 제한한다.

기준 결과의 공통 α(현재 0.25)를 그대로 사용한다. 정착 실패 등으로 원본 입력이 없는 14개 시연의 56개 손 조합은 각 조건에 동일한 입력 실패로 집계한다. 접촉점이 바뀌면 IK 및 DOT 힘 탐색은 같은 절차로 다시 계산한다. 하위 폴더는 `조건/물체/시연/손` 구조다. 시연별 `source.json`에 기하와 정착 자세 해시, 손가락별 접촉 후보 프레임 수를 남긴다.

- `by_hand.csv`에서 `targets_pct`는 전체 조합 중 접촉점 생성률이다. 전체 실행에서는 `dot_pct`가 DOT 시도 중 인양 성공률, `transfer_pct`가 DOT 성공 후 로봇손 성공률, `overall_pct`가 전체 대비 로봇손 성공률이다.
- `paired.csv`에는 기존 결과 대비 각 단계에서 새로 성공한 수와 실패로 바뀐 수가 나온다. `missing_recovered`는 기존 접촉 증거 부족 사례 중 새로 접촉점을 만든 수다. `common_evaluated`와 두 전달률은 양쪽 모두 DOT을 성공하고 로봇손 평가를 마친 동일한 시연·손 조합을 비교한다.
- `summary.csv`에서 각 시연의 상태와 오류를 확인한다. `*_change`는 새로 성공하면 1, 새로 실패하면 −1이다. 중간 집계는 두 조건이 모두 처리된 조합만 포함한다.

### DOT 선정 방식 비교 · B와 C

기존 `runs/full_alpha`의 공통 α 결과를 V2 기준으로 읽는다. 기본 실행은 2·3·4·5지를 모두 포함한다.

```bash
cd /media/robin/shMin/IROS2027
# 입력 목록과 범위만 확인
bash run_compare.sh physics --plan
# 정적 배치와 평형만 평가
bash run_compare.sh physics --targets-only --workers 6
# 로봇손 IK와 제어를 건너뛰고 DOT 인양까지 평가
bash run_compare.sh physics --dot-only --workers 6
# 기존 V2와 같은 순서로 선정, IK, DOT 인양, 성공한 DOT의 로봇손 인양까지 평가
bash run_compare.sh physics --workers 6
```

세 실행은 독립적이다. 기본 결과 폴더는 각각 `runs/physics_bc_targets`, `runs/physics_bc_dot`, `runs/physics_bc_full`이다. 중단 시 같은 명령에 `--resume`을 추가한다. `--methods B` 또는 `--methods C`로 한 방식만 선택할 수 있다. B 단독 실행에는 C의 저장 자료가 필요 없다. 일부 대상만 볼 때는 별도 폴더를 지정한다.

```bash
bash run_compare.sh physics --objects apple lemon cactus2 --fingers 2 3 4 5 \
  --workers 4 --output runs/physics_bc_example
```

| 방식 | 접촉점 선정과 검증 |
|---|---|
| V2 | 기존 HaCO + Geometry의 기하학적 점수로 선택한 조합을 같은 정착 자세에서 다시 검사한다. 인양 결과는 기존 기록을 읽는다. |
| B | V2의 손가락별 볼록 껍질 후보와 기존 선택점을 사용한다. 후보의 거리 비용, 법선, 관측 프레임과 공간 분포를 반영해 손가락당 최대 6개를 고른다. 간격을 통과한 조합 중 최대 24개를 정적 평형으로 평가한다. |
| C | 별도 HRDexDB Stage 3 실험의 최종 `targets.npz`를 읽는다. 메시 해시, 삼각형과 무게중심 좌표, 프레임, 사람 손가락 대응을 검증한다. 원래 점과 법선을 유지하고 V2 정착 자세에서 배치 및 평형을 다시 검사한다. |

B는 추가 접촉 정보나 Attention 추론을 사용하지 않는다. V2에는 후보 신뢰도 출력이 없어 해당 손가락의 최저 비용보다 DOT 지름만큼 비용이 높아지면 상대 가중치가 절반이 되도록 정했다. `--options`와 `--budget`으로 각각 후보 수와 평형 계산 예산을 조정할 수 있다. 기존 조합이 유효하면 첫 평가에 포함한다. C의 기본 입력은 `../VideoContacts2RobotGrasps/runs/stage03_dot_sets_smfyer97`이며 `--archive`로 변경할 수 있다. C의 3지는 DexEE에서 고른 점을 사람 손가락 역할에 따라 엄지·검지·중지에서 Wonik의 검지·중지·엄지 순서로 바꾼다. 이 결과는 손 모델 간 접촉점 전달을 포함한다.

반지름 4 mm인 DOT을 법선 방향으로 최대 2 mm 물려 물체와 탁자 충돌을 검사하고, 보정 후 중심 간 거리가 8 mm 이상인 조합을 허용한다. 물체 질량 0.12 kg, 마찰계수 0.8, 8방향 마찰 원뿔 근사, 법선력 범위 0.05–약 3.90 N에서 정규화한 힘·토크 잔차가 10⁻⁶ 이하면 평형을 만족한다. B는 평형이 가능한 조합 중 영상 후보 비용이 낮은 것을 우선하며, 가능한 조합이 없으면 잔차가 가장 작은 조합을 선택한다. **정적 평형에 실패해도 배치에 성공하면 인양 평가 대상으로 남긴다.** 인양 시 기존 DOT 힘 탐색과 공통 α(현재 0.25)를 그대로 사용한다.

- `by_hand.csv`의 `scope=v2`는 V2와 B의 전체 1,624건, `scope=stage03`은 C의 기록이 있는 동일 물체·시연·손가락 수 664건이다. 기본 자료에서 C는 원래 525건에 배치점이 있고 이 중 508건에 V2 입력이 있다. 배치 실패 139건과 정착 자세 누락은 해당 범위의 전체 분모에 남긴다. C에 기록이 없는 조합은 C의 실패로 세지 않는다.
- `placed_pct`와 `static_pct`는 전체 대비 배치율과 평형 충족률이다. `static_given_placed_pct`는 배치 성공 중 평형 충족률이다. `dot_pct`는 실제 DOT 시도 중 인양 성공률이며 `balanced_dot_pct`, `unbalanced_dot_pct`로 평형 판정별 성능을 확인한다. `transfer_pct`는 DOT 성공 중 로봇손 성공률이고 `overall_pct`는 전체 대비 로봇손 성공률이다.
- `paired.csv`에서 `left` 대비 `right`의 단계별 성공 증가와 감소를 확인한다. `common_attempts`는 양쪽 모두 DOT 인양을 시도한 수다. `--dot-only`로 실행하면 B와 C는 IK가 필요 없고 기존 V2 기록은 IK 이후의 시도만 있으므로 이 공통 집합도 함께 본다.
- `summary.csv`는 조합별 결과와 오류를 담는다. `B` 및 `C` 아래 각 손 폴더의 `selection.json`에서 좌표, 법선, 배치 판정, 잔차와 접촉력을 확인할 수 있다. `archive_balanced`는 원래 자세에서의 평형 판정이고 `balanced`는 V2 정착 자세에서의 판정이다.

### 기구학과 물리적 안정성 결합 · K와 KP

기존 `runs/physics_bc_full`과 연결된 `runs/full_alpha`를 읽는다. 기본 명령 하나로 후보 복원, 정적 평형 잔차 계산, 두 분기 학습, 평가 물체별 예측, IK, DOT 인양, 공통 α 로봇손 전달 평가와 보고서 생성을 진행한다.

```bash
cd /media/robin/shMin/IROS2027
bash run_compare.sh attention --workers 6
```

중단 후에는 같은 명령에 `--resume`을 추가한다. 후보는 시연·손별로 저장한다. 학습 도중 중단하면 두 모델의 학습부터 다시 진행한다. 예측 저장이 끝났으면 입력 및 예측 파일의 해시를 확인한 후 학습과 완료된 인양을 건너뛴다. 새 실험은 `--output`으로 다른 폴더를 정한다.

- `--plan`은 이전 실험의 범위와 계획을 읽는다. `--targets-only`는 학습과 정적 평가까지, `--dot-only`는 IK와 손 제어를 생략하고 DOT 인양까지 실행한다. 각 실행은 독립적이며 결과 폴더는 `runs/attention_targets`, `runs/attention_dot`, `runs/attention_full`로 구분한다.
- 현재 프로젝트 가상환경에는 CPU용 PyTorch 2.7.1을 설치했다. 새 환경에서는 `uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'`로 준비할 수 있다.

#### 무엇을 학습하는가

| 방식 | 선정 점수 | 학습 데이터 |
|---|---|---|
| K | 손끝 자세 적합도 비용 + 0.25 × 영상 후보 비용 | 현재 2·3·4·5지 손의 순기구학으로 얻은 손끝 위치와 법선 |
| KP | K 점수 + 가중치 × 물리 분기의 예측값 | K와 같은 모델 및 후보에 정적 힘·토크 잔차 학습을 추가 |

두 방식 모두 비용이 가장 작은 조합을 고른다. 기존 Fingerprint Cross-Attention 구조로 네 손에 공통인 모델을 새로 학습한다. 3지의 순서와 손끝 자세는 현재 Wonik 모델에서 가져온다. 손마다 순기구학으로 기준 자세 192개, 학습용 512개, 검증용 64개를 별도로 생성한다. 각 후보를 해당 손의 기준 자세와 비교해 최솟값을 사용한다. 손끝 배치가 비슷해도 실제로 접근 가능한지는 후속 IK와 충돌 검사를 통해 평가한다.

물리 분기는 무게중심 기준 접촉점 위치, 법선, 모멘트 방향, 중력 방향, 힘 한계와 물체 무게의 비, 마찰계수와 손가락 수를 입력받는다. 자기 어텐션으로 접촉점 사이의 관계를 계산하고 `log(1 + 정규화 평형 잔차)`를 회귀한다. 점수 결합 가중치는 모든 손에 동일한 `--weight 1.0`으로 고정했다. 이 값과 영상 후보 비용의 계수는 손 제어의 α와 독립적이다. 두 분기는 각자 학습하며 실제 인양 성공 여부는 평가에만 사용한다.

기본 설정은 `--seed 2027 --folds 5 --fk-epochs 8 --physics-epochs 20`이다. 같은 물체의 모든 시연과 네 손이 동일한 분할에 들어간다. 각 시연에는 그 물체를 학습에서 제외한 물리 모델의 예측만 쓴다. 평가용 정적 평형 잔차는 후보의 순위를 정할 때 사용하지 않는다. `split=unseen` 표기는 기존 α 보정에 쓰인 물체와의 구분이며 물리 모델의 학습 분할은 `fold`에서 확인한다.

#### 결과 읽기

- `report.md`에서 전체 및 손별 결과와 K에서 KP로 바뀌며 새로 성공하거나 실패한 건수를 본다. `summary.csv`는 개별 기록, `by_hand.csv`는 단계별 집계, `paired.csv`는 동일 시연·손 비교다.
- `scope=v2`는 전체 1,624건이다. K와 KP의 선택지는 B와 같은 1,283건에서 확보된다. 입력 누락과 배치 실패도 전체 분모에 포함한다. `scope=same_candidates`는 V2가 선택한 점이 후보에 있는 1,253건이다. 이 범위에서 V2·B·K·KP를 비교한다. `scope=stage03`은 C의 기록이 있는 664건이며 C는 별도 후보를 사용했다.
- `models/kinematic.json`에는 손별 FK 검증 결과, `validation.csv`에는 분할별 로그 잔차의 평균 절대 오차가 있다. `bank`에 후보와 LP 잔차, `scores`에 각 후보의 예측과 점수를 저장한다. `K`와 `KP`의 손별 `selection.json`에서 최종 선택과 정적 평형 판정을 확인할 수 있다.

### 누락된 손가락의 접촉 후보 복구 실험

`runs/attention_full`의 KP에서 필수 손가락 하나의 접촉 기록이 없어 배치에 실패한 시연 12건을 고정했다. 2·3·4·5지에서 각 3건을 뽑아 같은 12건에 네 방법을 적용한다. 방법 이름 A~D는 이 실험에만 쓰며, 위의 DOT 선정 방식 B·C와 구분한다.

| 방법 | 모든 손가락에 적용하는 접촉 조건 |
|---|---|
| A | 같은 프레임과 정점에서 HaCO 검출과 8 mm 이내의 기하 접촉 |
| B | A와 동일하며 거리를 10 mm로 변경 |
| C | 거리 제한 없이 HaCO가 검출한 정점을 물체 충돌 표면에 투영 |
| D | HaCO 확률과 표면 근접도를 연속 점수로 결합해 후보 선별과 순위에 반영 |

저장된 모든 프레임에서 MANO 정점과 물체의 볼록 껍질 위 최근접점을 사용한다. A·B에서는 기존 관통 보정 정점도 기하 접촉으로 유지한다. D의 시범 설정은 거리 `d`를 mm로 두고 관통 보정 정점은 0으로 처리한다. `s = (p_HaCO + exp(-0.5 × (d/6)²)) / 2`가 0.30 이상인 관측을 사용한다. 표면 후보와 관측점 사이의 거리와 `-8 ln(s)` mm를 제곱합의 제곱근으로 합쳐 가까우면서 신뢰도가 높은 관측을 우선한다. 가중치와 임계값은 탐색용으로 정했다. C·D에서는 먼 정점이 투영될 수 있어 후보 수와 인양 성능을 함께 본다.

기준 실험의 손 모델, 물체 초기 자세, 물체별 학습 제외 분할, KP 가중치, 후보 수, 제어 조건을 유지한다. 후보 조합은 바뀐 접촉 기록에서 다시 생성하고 기존 KP 모델로 점수를 계산한다.

```bash
cd /media/robin/shMin/IROS2027
bash run_compare.sh recovery --plan
bash run_compare.sh recovery --workers 3
```

- 기본 실행은 12건 × 4조건으로 총 48건이다. 배치 후 접근 자세를 구하고 DOT 인양에 성공한 건에 로봇손 인양을 시도한다. `--resume`을 추가하면 중단 후 같은 설정에서 저장되지 않은 건부터 이어간다.
- `--targets-only`는 배치와 정적 평형까지, `--dot-only`는 로봇손 자세 계산을 생략하고 DOT 인양까지 평가한다. 기본 저장 위치는 각각 `runs/recovery_targets`, `runs/recovery_dot`이며 전체 단계는 `runs/recovery_full`이다.
- `report.md`는 방법별 성공 건수/전체 12건, 누락 손가락의 HaCO 검출 여부별 배치율, 시연별 결과를 보여준다. HaCO 검출 8건은 네 방법의 공통 비교 대상이고 미검출 4건은 D가 접촉 후보를 보완할 수 있는지 확인하는 대상이다. `summary.csv`에 시연별 기록, `by_method.csv`에 방법별 집계가 있다. 이 표본으로는 기존 성공 사례의 유지율이나 전체 성공률 변화를 알 수 없다.

### 전체 1,624건에서 접촉 후보 생성 방식 비교

기존 `runs/attention_full`의 KP 평가를 기준으로 94종 물체의 406개 시연을 2·3·4·5지로 비교한다. 기본 방법은 위 복구 실험의 C와 D다. 같은 시연과 손에서 기존 성공을 얼마나 유지했고 새로 몇 건을 성공했는지 확인한다.

```bash
cd /media/robin/shMin/IROS2027
bash run_compare.sh recovery_batch --plan
bash run_compare.sh recovery_batch --workers 4
```

기존 KP는 DOT 배치 1,283/1,624건, DOT 인양 286/1,624건, 손 인양 183/1,624건이다. 물체가 테이블에 안정적으로 놓이지 않은 14개 시연의 56건은 모든 방법의 분모에 포함하고 입력 실패로 기록한다. 나머지 1,568건에 C와 D를 각각 적용하므로 새 평가 건수는 총 3,136건이다. 시연마다 접촉 정보를 한 번 계산해 네 손이 공유한다. 물체별 분할과 KP 모델, 공통 α 0.25는 그대로 사용한다. 기존 후보 조합이 없었던 물체도 원래 분할에 배정된 모델의 학습 목록에서 제외됐음을 확인한다.

기본 경로는 `runs/recovery_cd_all_full`이다. `report.md`에서 전체, 손별, 최초 12건 제외, 기존 배치 실패 사례의 성적과 손끝 동시 접촉 여부별 전환 성적을 볼 수 있다. `summary.csv`는 시연과 손별 결과, `by_hand.csv`는 단계별 집계, `paired.csv`는 방법 간 성공 유지·추가·손실 건수를 기록한다. 동시 접촉 비율은 실제 인양 중 측정하므로 이 지표와 결과의 관계만으로 인과관계를 판단할 수 없다.

- 중단 시 같은 명령에 `--resume`을 추가한다. 완료된 시연과 손의 결과는 다시 계산하지 않는다.
- `--targets-only`로 배치와 정적 평형만 평가할 수 있다. `--methods A B C D`는 네 조건 모두 선택한다.
- 기존 배치 실패만 확대하려면 `bash run_compare.sh recovery_batch --failed-only --methods A B C D --workers 4`를 사용한다. 방법별 341건 중 56건은 입력 실패로 유지하고 285건을 평가한다. 결과는 `runs/recovery_abcd_failed_full`에 저장한다.

### HACO D 표면 샘플링과 초기 자세 복구

기존 `runs/recovery_abcd_all_full`의 D 결과를 읽어서 같은 시연·손의 `D_surface` 결과와 비교한다. 기존 D의 배치 성공은 1,560/1,624건이다. 실패한 64건 중 56건은 자세 초기화, 4건은 후보 중첩, 4건은 높이 제한에서 발생했다. 아래 두 명령은 독립적으로 실행할 수 있다.

```bash
cd /media/robin/shMin/IROS2027
# 기존 D에서 배치에 실패한 64건만 배치와 정적 평형까지 확인
bash run_compare.sh surface_batch --failed-only --targets-only --workers 4
# 전체 1,624건에 새 방식 적용 후 DOT 인양과 로봇손 인양까지 비교
bash run_compare.sh surface_batch --workers 4
```

- 첫 명령의 결과는 `runs/haco_d_surface_failed_targets`, 두 번째 명령의 결과는 `runs/haco_d_surface_all_full`에 저장한다. `--plan`은 대상과 입력 파일을 확인한다. 중단 후에는 같은 명령에 `--resume`을 추가한다. `--output`으로 새 폴더를 지정할 수 있다.
- 초기화에 성공한 392개 시연은 기존 자세를 쓴다. 실패한 14개는 저장된 자세나 최초 자세에서 물체 최저점을 테이블에 맞추고, 손을 멀리 둔 채 최대 24초 기다린다. 실패하면 질량중심을 지지하는 가까운 Hull 면이 있을 때만 초기 기울기를 15도 이내로 바꿔 한 번 더 시도한다. 이 한도는 초기 보정에 적용하며 자유롭게 움직인 뒤의 회전량도 기록한다.
- 0.6초 연속으로 지지력과 위치·회전 안정성 조건을 만족하고 선속도 5 mm/s, 각속도 0.10 rad/s 이하여야 한다. 최종 최저점의 높이 오차 허용량은 1 mm다. 자세를 확보하지 못한 사례는 분모에 남긴다. 네 손이 시연별 자세를 공유하며 `D_surface/<물체>/<시연>/support.json`에 복구 내역을 저장한다.
- 원본 mesh의 삼각형 넓이에 비례해 기본 2,048개 점을 추가한다. `--samples`로 개수를 조정할 수 있다. 기존 Hull 꼭짓점도 후보로 유지한다. 면 위의 점은 원본 삼각형 ID와 무게중심 좌표로 기록한다. 법선은 가장 가까운 Convex Hull 지지 평면에서 구하고, 15 mm 고정 높이 제한을 새 후보군에 적용하지 않는다. 반지름 4 mm 구로 물체·테이블 충돌과 DOT 간격을 검사한다.
- 기존 D의 접촉 확률 결합, KP 가중치, 손가락당 후보 6개, 조합 평가 한도 24개와 제어 설정을 유지한다. 새 후보군에서 분리 가능한 조합이 없을 때만 기존 D의 꼭짓점 선정을 다시 시도한다. 인양 결과로 후보를 고르지 않는다.
- `report.md`와 `by_hand.csv`에는 전체 및 손별 성공 건수와 분모가 나온다. `summary.csv`의 `original_placement`, `pose_kind`, `face_dots`로 기존 실패 이유, 초기화 방식, 선택된 면 내부 DOT 개수를 확인한다. `paired.csv`에는 단계별 성공 증가·손실 건수가 나온다. 기존 성공 사례의 손실과 전체 성공률은 전체 실험에서 확인한다.

### 로컬 입력 재구성

이 작업 폴더에는 준비가 끝나 있다. 다른 환경에서는 아래 설치 절차로 Python과 원본 손 모델을 준비한 뒤, 같은 HRDexDB 배치 파일이 있을 때 다음 명령을 실행한다. 모델, 데이터, 영상은 Git 관리에서 제외한다.

```bash
.venv/bin/python -m video_grasps.compare.prepare \
  --batch /media/robin/shMin/VideoContacts2RobotGrasps/runs/hrdex_at_contact_hold_rga4772g
```

[Wonik 공식 3지 패키지](https://github.com/Wonikrobotics-git/allegro_hand_ros2_v5-3Finger/tree/ac706ae5714a2f82fef5fc0d3216e110d3c2ecc4)의 URDF와 STL을 MJCF로 변환한다. 인접한 손바닥과 손가락 뿌리의 세 쌍은 공식 SRDF를 따라 충돌에서 제외한다. 손바닥 질량중심과 관성, 관절 감쇠·마찰, 위치 서보 이득과 토크 한도는 `video_grasps/compare/prepare.py`의 시뮬레이션 가정이며 실물에서 보정하지 않았다.

## 기존 4지 기준 실험의 처리 단계

| 단계 | 처리 내용 | 코드 |
|---|---|---|
| 1 | 사람 손의 HaCO 접촉 영역으로 전체 시연의 로봇 관절과 손목 자세를 맞춘다. | [리타게팅](video_grasps/stage01_retarget/native_haco.py) |
| 2 | 로봇 모델에서 지문면을 샘플링하고 손가락별 순서를 고정한다. | [손끝 패치](video_grasps/stage02_fingertips/patches.py) |
| 3 | HaCO 검출 프레임에서 로봇 패드와 물체 메시 사이의 대응을 손가락별로 요약한다. 외부 Net1·Net2가 제안한 네 점의 조합을 지문면 자세와 비교한다. | [접촉 요약](video_grasps/stage03_surface_targets/robot_contacts.py) · [교차 어텐션](video_grasps/stage03_surface_targets/fingerprint_attention.py) |
| 4 | 공통 손목과 관절 범위 안에서 네 패드가 함께 닿을 수 있는 위치를 찾는다. 원본 표면과 충돌 형상의 차이를 점검한 뒤 손가락을 벌린다. | [자세 탐색](video_grasps/stage04_approach/surface_fit.py) · [벌림과 닫힘](video_grasps/stage04_approach/open_closure.py) |
| 5 | 가상 손끝 네 개를 점에 놓고 법선 방향 힘을 탐색한다. 성공한 힘으로 벌린 자세부터 다시 접근하고 물체가 받는 3차원 힘을 기록한다. | [힘 탐색](video_grasps/stage05_lift/normal_search.py) · [dot 인양](video_grasps/stage05_lift/force_transfer.py) |
| 6 | 손가락별 첫 접촉 위치를 고정하고 매 시점의 목표 힘과 실측 힘 차이로 관절 명령을 조절한다. | [힘 제어](video_grasps/stage06_robot_hand/first_touch_control.py) · [평가](video_grasps/stage06_robot_hand/first_touch.py) |

## 기준 조건과 판정

- 물체 질량 0.12 kg, 미끄럼 마찰계수 0.8, 물리 시간 간격 2 ms, 목표 인양 높이 10 cm를 사용한다. 형상에 따른 차이를 보기 위해 물체마다 같은 질량을 적용한다.
- dot 반경은 4 mm다. 손가락별 법선 명령은 0.075–2.5 N 범위에서 탐색한다. 성공한 후보 중 명령 합이 작은 조합을 선택한다. 전역 최솟값을 보장하지 않는다.
- 로봇 손끝은 0.05 N부터 첫 접촉을 등록한다. 물체와 패드의 각 좌표계에서 8 mm 이내의 접촉을 추적한다. dot이 물체에 전달한 힘을 물체 좌표계에 저장하고, 매 시점의 물체 방향에 맞춰 회전한다. 힘 오차를 PI 제어로 보정하고 접촉점 자코비안의 전치로 관절 토크를 계산한다.
- **물리 인양**은 물체가 탁자에서 떨어지고 손이 무게의 절반 이상을 위로 지지하며 손도 탁자에 기대지 않는 조건을 확인한다. 상승량과 바닥 여유가 모두 8 cm 이상인 상태를 마지막 0.4초 이상 유지해야 한다.
- **엄격 판정**은 물리 인양과 함께 네이티브 모델의 제약과 모든 시점의 손–물체 비음수 간격을 확인한다.

레몬 한 시연에서 마지막 상승량은 약 9.84 cm, 유지 시간은 0.848초였다. 물리 인양은 성공했다. 0.884초에 손–물체 간격이 약 −0.024 mm로 측정돼 엄격 판정은 실패했다. 이 사례에서 유지 구간 내내 네 손가락이 모두 닿았다. 이 기록은 위의 V2 비교와 별도의 실험이다.

## 설치와 입력

Python 3.10 또는 3.11을 사용한다. [리타게팅 모듈의 모델 준비 절차](https://github.com/sh-min/ContactGuidedGraspRetargeting/tree/1235904d6c94ade0f5eb549a07570270e58a9be3)에 따라 원본 손 모델을 준비한다.

```bash
python -m pip install -e .
export CGR_MODEL_DIR="$PWD/models"
python -m unittest discover -s tests
```

이 저장소는 단계별 모듈과 준비된 장면에서 실행하는 5·6단계 평가 도구를 제공한다. HRDexDB 원본, MANO, HaCO, Net1·Net2, 지문면 어텐션 가중치 및 자세 데이터, 생성 장면, 워크스테이션용 배치 스크립트는 포함하지 않는다. 3단계 어텐션에는 PyTorch가 필요하다.

1단계에 사용할 카메라 보정과 물체·사람 손의 메시가 준비되어 있으면 다음과 같이 LEAP 자세를 생성한다.

```bash
python -m video_grasps.stage01_retarget refit --hand leap_hand \
  --source measurements --haco-reference measurements/haco_reference.npz \
  --output leap_hand --sigma 2.5 --max-iterations 60
```

2–4단계의 결과를 아래 규격으로 준비한다. 한 사례에서 생성한 장면, 접촉점, 시연, 관절 계획을 함께 사용한다.

| 파일 | 내용 |
|---|---|
| `leap_hand/geometry.npz`, `leap_hand/trajectory.npz` | 1단계의 물체 메시와 같은 시연의 관절 궤적 |
| `case/scene.xml` | 자유 물체와 탁자, LEAP 모델을 포함한 MuJoCo 장면. 손끝과 물체의 접촉 마진은 0.1 mm |
| `case/settled_pose.npy` | 탁자에 정착한 물체의 4×4 월드 변환 |
| `case/targets.npz` | 손 이름과 손가락 순서, 손가락별 원본 프레임, 물체 좌표계 점과 바깥 법선, 삼각형 번호와 무게중심 좌표, 모델·기하·궤적 해시 |
| `case/commands.npz` | 고정된 손목에서 벌림부터 닫힘까지의 `time_s`, `phase`, `wrist_world`, `controls`, `reset_actuator_controls`. 마지막 단계는 `squeeze` |

## dot 인양과 로봇손 평가

두 명령 모두 `run`을 `plan`으로 바꾸면 시뮬레이션을 진행하지 않고 입력을 검사한다. 각 실행에는 새 출력 폴더를 쓴다. 5단계의 접근 인양이 성공해야 6단계로 진행한다.

```bash
python -m video_grasps.stage05_lift.force_transfer run \
  --case case --source leap_hand --output dots && \
python -m video_grasps.stage06_robot_hand.first_touch run \
  --scene-dir case --dot-dir dots/aligned_approach \
  --geometry leap_hand/geometry.npz --output native
```

- `dots/force_search.json`에 각 힘 조합의 성공 여부가 남는다.
- `dots/aligned_approach/episode.npz`에 각 dot이 물체에 전달한 힘과 물체 회전이 남는다.
- `native/summary.json`에서 `physical_success`와 `strict_success`를 구분한다. `native/replay.npz`에 자세와 간격을, `native/dot_vs_native_forces.npz`에 손가락별 첫 접촉점과 목표·실측 힘을 저장한다.
