# D_surface 기준의 네 가지 후속 실험

[기준 결과](benchmarks/d_surface_v1/report.md)는 `d-surface-v1` 태그에 고정했다. 동일한 시연과 손에 대해 각 실험을 D_surface와 독립적으로 비교한다. 물체별 데이터 분할, KP 가중치, 공통 제어 계수 α = 0.25는 유지한다. [네 실험의 결과](benchmarks/history/report.md) 중 Position을 [현재 1단계](DOT_STAGE1.md)에 채택하면서 접촉점 선정 시점을 정착 전으로 옮겼다.

## 실행 환경

로컬 프로젝트 경로는 `/media/robin/shMin/IROS2027`이다. 기존 모델과 HRDexDB 원본, `runs/attention_full`의 체크포인트, `runs/haco_d_surface_all_full`의 장면·접촉점·자세·측정 파일이 필요하다. Git에 보관한 요약 CSV만으로는 인양을 재생할 수 없다. 기존 가상환경에 추가하는 패키지는 다음 두 개다.

```bash
.venv/bin/python -m pip install coacd==1.0.14 point-cloud-utils==0.34.0
```

## 실행 순서

`--plan`은 기준 결과와 체크포인트를 확인하고 대상 수를 출력한다. 시뮬레이션과 결과 폴더 생성은 생략한다.

```bash
cd /media/robin/shMin/IROS2027
bash run_compare.sh experiments --plan
bash run_compare.sh experiments --workers 4
```

기본 출력은 `runs/d_surface_v1_all_full/`이다. 중단 후 첫 번째 명령으로 재사용 가능한 결과와 남은 건수를 읽기 전용으로 확인한다. 두 번째 명령으로 완료된 시연과 손을 건너뛰고 이어서 실행한다.

```bash
bash run_compare.sh experiments --workers 4 --resume --plan
bash run_compare.sh experiments --workers 4 --resume
```

면적이 0인 삼각형 때문에 최근접점의 좌표가 유효하지 않으면 해당 관측만 유효한 면에 다시 투영한다. 가느다란 삼각형에서 좌표 오차가 남으면 세 변과 면 내부의 최근접점을 직접 계산하고, 메시까지의 실제 거리와 대조한다. 기존 삼각형 번호 체계와 정상 관측은 유지한다. 검증에 실패하면 해당 시연의 `group_error.log`에 예외를 남긴다.

커밋 `cee2bc6` 또는 `71d6f36`에서 시작한 실행은 투영 오류 수정에 한해 [파일 해시](video_grasps/compare/mesh_retry.json)를 대조한 후 재개할 수 있다. 재개 시 이전 설정을 각각 `config.before-mesh-retry.json` 또는 `config.before-thin-triangle-retry.json`으로 보존한다. 그 밖에 소스, 패키지 버전, 기준 입력 또는 설정이 바뀌었다면 새 `--output`을 지정한다.

물체와 손을 제한하거나, 인양 없이 DOT 배치와 정적 평형만 평가할 수도 있다.

```bash
bash run_compare.sh experiments --objects clothes_hanger book lemon --fingers 2 3 4 5 \
  --targets-only --workers 4 --output runs/d_surface_check
```

각 방법을 따로 실행할 때는 아래 명령 중 하나를 사용한다. 각각 별도의 결과 폴더를 만든다.

```bash
bash run_compare.sh experiments --experiments coacd --threshold 0.05 --max-parts 32
bash run_compare.sh experiments --experiments force --forces 1 2.5 3.75
bash run_compare.sh experiments --experiments soft --torsion-mm 2
bash run_compare.sh experiments --experiments position --radius-mm 10 --passes 2
```

## 실험 설계

| 실험 | 비교 대상 | 변경 내용 |
|---|---:|---|
| 1. CoACD | 1,624건 | 오목한 부위의 충돌 형상과 접촉 후보 재계산 |
| 2. Force Sweep | 하중별 1,624건, 총 4,872건 | 각 DOT에 1.0, 2.5, 3.75 N의 법선력을 각각 명령 |
| 3. Soft Finger | 2지 406건 | 정적 평형과 DOT 인양에 비틀림 마찰 추가 |
| 4. Position | 1,624건 | 손가락마다 기존 접촉점에서 10 mm 이내를 탐색 |

물체 94종의 시연 406개에 손 4종을 대응한 기준 사례는 1,624건이다. 기본 실행의 조건별 평가 건수는 총 8,526건이다. 초기화 실패 210건을 분모에 유지하고, 8,316건을 처리 대상으로 삼는다. 배치 또는 손 자세 계산에 실패하면 DOT 인양을 건너뛴다. DOT 인양에 성공한 경우에만 로봇손으로 힘을 전달한다. 따라서 처리 대상 수와 실제 인양 시도 수는 다를 수 있다.

### 1. CoACD

원본 메시를 여러 볼록 조각으로 분해해 하나의 강체로 사용한다. 질량, 질량중심, 관성, 시작 자세를 유지하고 DOT과 로봇손이 같은 조각들을 사용한다. 분해 후 최저점이 테이블 높이와 1 mm 넘게 차이 나면 `collider_height`로 기록한다. 같은 메시와 옵션의 분해 결과는 재사용한다.

기존 단일 볼록 껍질이 빈 공간에 만든 접촉을 피하기 위해 MANO 관측을 원본 삼각형에 다시 투영하고 HaCO 신뢰도와 결합한다. 기존 DOT을 위치 기준으로 두고 분해된 형상의 법선과 충돌 검사를 사용해 후보를 다시 고른다. **충돌 형상과 관측 재투영이 함께 달라지는 실험**이다. 닫히지 않은 메시에서는 내부·외부 판별이 부정확할 수 있다.

### 2. Force Sweep

기존 접촉점, 법선, 손 자세를 고정하고 모든 손끝에 같은 법선력 목표를 준다. 하중마다 한 번씩 독립적으로 시도하며 DOT 하나의 모터 힘 크기는 5 N으로 제한한다. 기준 D_surface는 여러 하중 후보를 탐색하므로 힘 자체의 영향은 고정 하중 세 조건 사이에서 비교한다.

`balanced`는 허용 범위 안에서 평형을 만족하는 힘이 존재하는지, `command_balanced`는 지정한 법선력에서 가능한지 나타낸다. 인양·유지 구간의 평균 실측 법선력과 모터 한계 도달 비율은 `mean_load_n`, `motor_saturation_fraction`에 기록한다.

### 3. Soft Finger

2지의 기존 접촉점과 손 자세를 재사용한다. 정적 평형 계산에서는 접선력과 비틀림 모멘트가 법선력 예산을 공유한다. MuJoCo의 DOT 접촉은 `condim=4`로 설정한다. 비틀림 마찰 계수 2 mm는 실험용 가정이다. DOT의 모멘트를 측정하지만 기존 로봇손 제어기는 접촉력만 추종한다. 손끝에 별도 비틀림 토크를 명령하지 않는다.

### 4. Position

기준점의 접평면에서 5 mm와 10 mm 두 원 위의 각 8개 방향을 원본 메시로 투영한다. 기준점도 후보로 유지한다. 원래 손가락 대응, 최대 이동 거리, 법선 방향, 충돌과 DOT 간격을 검사한다. 손가락별로 최대 두 차례 순회하면서 정적 평형을 우선하고, 평형인 경우 최대 법선력을, 불평형인 경우 평형 잔차를 줄인다. 평균 이동 거리를 탐색 반경으로 나눈 값에 0.01을 곱해 비용에 더한다. 위치를 확정한 후 손 자세를 다시 계산한다. 후보 선택에 인양 성패를 사용하지 않는다.

## 결과 읽기

| 파일 | 확인할 내용 |
|---|---|
| `report.md` | 기준과 실험별 성공 건수, 전체 분모, 비율 및 성공 전환 |
| `summary.csv` | 시연·손·조건별 단계, 실패 사유, 개별 측정값 |
| `by_hand.csv` | 전체와 손별 배치, 정적 평형, 인양, 지정 접촉, 엄격 성공 |
| `paired.csv` | 같은 시연과 손에서 기존 성공 유지, 신규 성공, 기존 성공 중 실패 |
| `force_response.csv` | 하중별 DOT과 손의 성패, 최초 성공 하중, 더 큰 힘에서 다시 실패한 여부 |
| `config.json` | 비교에 사용한 입력, 모델, 소스 해시와 설정 |

`force_response.csv`는 힘 실험과 인양을 포함한 경우에만 생성된다. 빈칸은 해당 단계 미시도다. `first_success_n`은 시험한 하중 중 성공한 최솟값이다. `lost_at_higher_force`는 모든 하중을 시도한 사례에서만 판정한다. 손 인양 성공, 지정 손가락 접촉 성공, 엄격 성공은 서로 구분해 해석한다.
