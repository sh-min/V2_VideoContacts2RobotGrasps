# Convex Hull과 원본 메시의 접촉 방향 비교

평가 대상은 **영상 자세에서 KP가 선택한 초기 DOT**이다. 기존 [1단계](DOT_STAGE1.md)의 Position 보정 전 좌표가 A에 해당한다. DOT 생성 이후에 합력과 정적 평형을 측정한다. 물체 정착, 위치 최적화, IK, 인양, 로봇손 전이는 실행하지 않는다.

## 네 조건

| 방법 | 사람 관측을 투영하는 표면 | DOT에 부여하는 법선 | MuJoCo 충돌 형상 |
|---|---|---|---|
| A | 단일 Convex Hull | 기존 Hull | 단일 Convex Hull |
| B | 원본 삼각형 메시 | 원본 위치에서 가장 가까운 CoACD 조각 면 | 표준 CoACD |
| C | 원본 삼각형 메시 | 원본 메시 | 표준 CoACD |
| D | 원본 삼각형 메시 | 원본 메시 | 정밀 CoACD |

각 방법은 모든 지정 사례에서 독립적으로 하나의 후보 목록을 평가한다. 한 방법의 결과나 성공 여부를 다른 방법의 선택에 사용하지 않는다.

- 물체 방향과 수평 위치는 영상의 초기값을 유지한다. 모든 조건에서 원본 메시 최저점만 탁자 높이에 맞춘다. 충돌 형상의 실제 최저점 `bottom_m`도 기록한다. 정착 가능성은 이 단계에서 평가하지 않는다.
- A는 기존 HaCO + 근접도 관측과 V2 위치 기준을 사용한다. B·C·D는 원래 MANO 정점을 원본 메시로 재투영하고 기존 CoACD 실험의 HaCO + 근접도 계산을 공유한다. 손가락별 위치 기준은 충돌 검사 전에 원본 관측과의 거리 및 신뢰도로 정한다. 과거 D_surface의 DOT을 가져오지 않는다.
- 네 방법 모두 원본 메시에서 Hull 꼭짓점에 해당하는 정점과 면 표본 2,048개를 사용한다. B·C·D에서 정점의 위치만 공유하며 Hull 법선은 쓰지 않는다. C·D는 삼각형의 정점 순서에서 얻은 면 법선과 인접 면들의 단위 법선을 평균한 정점 법선을 사용한다. 유효하지 않은 법선은 제외한다.
- 각 방법의 법선을 따라 반지름 4 mm의 DOT을 배치한다. 중심 간격 8 mm, 법선 방향 정렬 한도 2 mm, 손가락별 후보 최대 6개, KP 평가 조합 최대 24개를 유지한다. KP와 후보 정렬에는 기존의 물리 예측 점수가 들어간다. 정적 평형 LP는 KP가 결정한 좌표를 바꾸지 않는다.
- 표준 CoACD는 기존 실험과 같은 `threshold=0.05`, 최대 32조각, seed 0이다. D의 실험 기본값은 `threshold=0.01`, 최대 128조각, 전처리 해상도 100, 표본 해상도 4,000, seed 0이다. 실제 조각 수는 물체마다 다르다. D의 설정은 비교를 위한 선택이며 세부 형상 보존을 보장하지 않는다.

B와 C는 법선 선택의 영향, C와 D는 충돌 형상 분해 설정의 영향을 비교한다. A와 B에서는 투영, 위치 기준, 법선과 충돌 형상이 함께 달라진다.

## 실행

[입력 준비](DOT_STAGE1.md#입력-준비)와 동일한 환경을 사용한다. `runs/attention_full`의 KP 체크포인트와 HRDexDB 배치, 네 손의 모델, `coacd==1.0.14`와 `point-cloud-utils==0.34.0`이 필요하다. 프로젝트 루트에서 실행한다.

### 합력 방향 실패 207건

[고정 목록](benchmarks/hull_abcd/force_207.csv)은 `dot-stage1-v1`의 보정 전 3∼5지 중 허용 마찰 방향의 음이 아닌 선형결합으로 중력을 지지할 수 없었던 조합이다. 물체 37종, 시연 97개에서 3지 53건, 4지 75건, 5지 79건이다. 방법별 207건, 총 828건이다. A의 실패를 기준으로 뽑은 집합이므로 전체 성공률은 아래 전체 실험에서 계산한다.

```bash
bash run_compare.sh hull_abcd --scope focus --plan
bash run_compare.sh hull_abcd --scope focus --workers 4
```

기본 보고서는 `runs/hull_abcd_focus207/report.md`에 생성된다.

### 전체 1,624건

물체 94종, 시연 406개, 손 4종을 평가한다. 방법별 1,624건, 총 6,496건이다. 207건 실험과 별개로 실행할 수 있다.

```bash
bash run_compare.sh hull_abcd --scope all --plan
bash run_compare.sh hull_abcd --scope all --workers 4
```

기본 보고서는 `runs/hull_abcd_all1624/report.md`에 생성된다. A의 대조 수치는 보정 전 DOT 생성 1,624/1,624건과 평형 726/1,624건이다. 기존 보정 후 평형 903/1,624건은 별도의 결과다.

### 실행 중 진행 확인과 D 분해 미리 계산

전체 실험은 시연 하나의 네 조건과 네 손이 모두 끝날 때마다 16건씩 진행을 표시한다. 별도 터미널에서 아래 명령으로 완주한 시연에 해당하는 건수, 중간 저장까지 포함한 건수, 마지막 저장 시각, D 분해 현황을 읽을 수 있다. 저장 건수에는 DOT 배치에 실패한 결과도 포함된다.

```bash
watch -n 30 .venv/bin/python -B hull_cache.py
```

CPU와 메모리에 여유가 있으면 별도 터미널에서 다음 명령으로 작업자 두 개를 추가해 뒤쪽 물체부터 D 분해를 미리 계산한다. 기존 실행의 설정과 분해 함수를 그대로 사용하며, 실험 결과와 보고서는 본 실행만 기록한다. 이미 분해 중인 물체는 건너뛴다. 현재 물체의 계산 시간에는 도움이 되지 않는다. 두 명령 모두 다른 실행을 조회하려면 `--run runs/hull_abcd_focus207`처럼 경로를 지정한다.

```bash
.venv/bin/python -B hull_cache.py --prefetch 2
```

### 부분 실행과 재개

전체 실험이 중단됐다면 기존 폴더에서 이어간다. 첫 명령은 설정 호환성만 검사한다.

```bash
bash run_compare.sh hull_abcd --scope all --resume --workers 4 --plan
bash run_compare.sh hull_abcd --scope all --resume --workers 4
```

재개 시 시연별로 저장된 결과의 해시를 확인하고 빠진 손과 방법만 계산한다. 터미널의 진행 건수는 다시 집계된다. 이전 오류는 `run_error.log`에 남으며 완료 여부는 `completed.json`으로 확인한다.

정밀 CoACD가 꼭짓점 1∼3개인 조각을 반환하면 D에서 해당 조각만 제외한다. 입체가 하나도 남지 않거나 좌표가 유효하지 않으면 오류를 기록한다. 물체와 시연은 모두 평가 대상에 유지한다. 제외한 조각의 위치에 따라 충돌 판정이 달라질 수 있다. 해당 형상은 `*.solid-v1.npz`에 따로 저장하며 `fragment_indices`와 `fragment_<번호>`에 원래 번호와 좌표를 남긴다. `selection.json`과 최종 보고서에서도 해당 사례를 확인할 수 있다.

이 수정 직전 실행은 [수정 전후 코드 해시](benchmarks/hull_abcd/solid_v1.json)와 나머지 모든 설정이 일치할 때만 재개한다. 기존 `config.json`과 결과는 유지하고 `solid_resume.json`에 변경 이력을 저장한다. 재개 후 새 결과에는 이 파일의 해시를 기록한다.

일부 시연만 별도 폴더에 실행하거나 207건 실험을 이어가는 예시는 다음과 같다.

```bash
bash run_compare.sh hull_abcd --scope focus --cases attached_container/0 attached_container/4 \
  --fingers 4 --workers 2 --output runs/hull_abcd_container

bash run_compare.sh hull_abcd --scope focus --resume --workers 4
```

- `--plan`은 실행 목록과 입력 설정만 확인한다. `--cases`, `--fingers`, `--arms B C D`는 선택한 범위의 교집합으로 동작한다. 일부 조건만 실행할 때는 별도 `--output`을 지정한다.
- 첫 실행은 새 폴더를 사용한다. 중단된 실행은 동일한 옵션에 `--resume`을 추가하면 된다. 작업자 수는 바꿀 수 있다. 실행 오류는 생성 실패와 구분하고 `run_error.log`에 기록한다. 기존 결과와 충돌 형상 캐시의 해시가 달라지면 재개를 중단한다.
- D의 `--fine-threshold`, `--fine-parts`, `--fine-preprocess`를 바꿀 때는 새 출력 경로를 사용한다. 분해는 물체 메시와 옵션별로 `.cache/hull_abcd/<CoACD 버전>`에 저장한다. B와 C는 동일한 분해를 읽는다.

## 판정과 저장 파일

| 파일 | 확인할 내용 |
|---|---|
| `report.md`, `by_hand.csv` | 방법별 전체 및 손별 분모, 생성·대향·합력·평형 건수, 실패 유형 |
| `summary.csv` | 시연·손·방법별 결과, 관측 프레임 수, 실제 조각 수, 잔차와 오차 |
| `paired.csv` | 방법 쌍별 유지·추가·손실과 두 방법 모두 배치한 사례에서의 비교 |
| `inputs/<물체>/<시연>/` | 공통 기준 자세와 원본 파일 해시 |
| `<방법>/<물체>/<시연>/<손가락 수>f/` | `selection.json`, `result.json` 및 배치 성공 시 `targets.npz` |
| `config.json`, `completed.json` | 실행 조건과 완료된 결과의 해시 |

1. 사람 관측 비교는 네 방법에서 같은 정점을 사용한다. HaCO 마스크와 기존 D 관측에 모두 포함되고 원본까지 6 mm 이내인 MANO 정점을 고른다. 같은 프레임에서 엄지와 다른 대상 손가락이 관측되면 유효 프레임이다. 둘의 평균 법선 각도가 90°를 초과하는 프레임이 과반이면 대향 관측으로 센다. `mesh_opposed_frames`, `opposed_frames`, `collision_opposed_frames`는 각각 원본, 선정 법선 방식, 충돌 형상을 평가한다. 이 조건은 DOT 생성에 사용하지 않는다.
2. `placed`는 손가락 수만큼 충돌 검사와 간격 검사를 통과한 경우다. `opposed`는 실제 선정된 엄지와 다른 DOT 중 하나 이상의 법선 각도가 90°를 초과한 경우다. `max_part_angle_deg`는 선정 법선과 가장 가까운 CoACD 면 법선의 최대 각도 차이다. 열린 메시와 조각의 내부 경계에서 법선 해석에 주의한다.
3. 마찰계수 0.8과 8방향 마찰 근사에서 `force_possible`은 하중 상·하한 없이 중력 반대 방향의 합력을 만들 수 있는지, `wrench_possible`은 회전까지 상쇄할 수 있는지 검사한다. `balanced`는 법선력 0.05∼약 3.90 N을 적용한 기존 정적 평형 조건이다. 잔차 허용치는 10⁻⁶이다.
4. `group`에 생성 실패 원인 또는 `force_direction`, `torque`, `load_limits`, `balanced`를 기록한다. 배치에 실패한 건은 전체 성공률 분모에 남긴다. 정적 평형에 실패해도 배치한 DOT은 보관한다.

이 실험은 초기 DOT 진단 전용이다. 출력 폴더에 기존 `dot_stage1 --lift-from`을 적용하면 안 된다. 인양 단계에서 조건별 충돌 형상과 동일한 DOT을 재구성하는 별도 작업이 필요하다.
