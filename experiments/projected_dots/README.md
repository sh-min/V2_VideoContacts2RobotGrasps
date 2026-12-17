# 실험 C · 손끝 관통 보정과 DOT 위치 갱신

실험 B의 접촉 관측, KP 가중치, 실제 질량, 충돌 장면과 최종 판정 기준을 유지한다.
모든 사례에 동일한 C 알고리즘을 적용한다. B 결과는 실험 대상 선정과 사후 비교에만 쓴다.
CPU에서 병렬 실행하며 학습이나 동적 인양은 수행하지 않는다.

## 실행

기본 실행 대상은 B의 1,336건 중 DOT 생성에 실패한 364건이다. `--plan`은 입력과
대상 목록을 검증한다. 실행 전에 B의 기록별 체크섬과 코드 및 원본 입력을 대조한다.

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh project-dots --plan
bash run_gpu.sh project-dots --workers 6
```

진행 상황을 확인하거나 중단된 실행을 이어갈 수 있다. 재개 시 작업자 수는 바꿀 수 있다.

```bash
bash run_gpu.sh project-dots --status
bash run_gpu.sh project-dots --workers 6 --resume
```

전체 성공률과 기존 성공 사례의 탈락 수는 전체 1,336건을 별도로 실행해 확인한다.
전체 실행의 진행 확인과 재개에도 `--cohort all`을 붙인다.

```bash
bash run_gpu.sh project-dots --cohort all --workers 6
```

특정 조합만 확인하려면 출력 경로를 따로 지정한다.

```bash
bash run_gpu.sh project-dots --cases banana/0 --fingers 5 --workers 1 \
  --output runs/projected_dots_C_banana
```

## 계산 과정

1. B의 기하학적 사전 검사와 순위 기준으로 초기 DOT 조합을 고른다. 기본 상위 3개 조합에서
   각 2가지 초기 손 자세를 사용한다. 2지 폭·법선 조건을 통과한 조합이 없으면
   `outside_hand_bounds`로 기록한다. B의 실패 364건 중 1건이 여기에 해당한다.
2. 각 초기 자세에서 먼저 손목과 관절을 정렬하고, 이어서 SLSQP로 같은 손의 자세를 보정한다.
   각 패드와 MuJoCo 물체 충돌체 사이의 최소 부호 거리 g를 매번 갱신한다.
   g가 음수이면 관통이다. 목표는 g = 0이고 손가락별 부등식으로 g ≥ −0.999mm를 건다.
   수치 오차를 위해 최적화에만 0.001mm 여유를 둔다. 기본 `--steps 40` 중 정렬은 최대
   20회, 나머지는 제약 최적화에 쓴다. 초기 자세 준비와 최종 검사는 별도다.
3. 남은 관통 깊이만큼 충돌 분리 방향으로 옮긴 가상의 패드 앞면 점을 구한다. 이 점을 향한
   전체 이동과 절반 이동을 후보로 삼아 근처의 노출된 충돌 삼각형에 투영한다.
   영상에 대응하는 원본 메시 삼각형으로 다시 옮겨 표면 법선, 삼각형 내부 좌표와 영상 프레임을
   기록한다. 최초 DOT에서 최대 10mm 이내로 제한하고 DOT 구와 물체·테이블·다른 DOT의 충돌을
   검사한다. 기준 이동량은 반복 중에도 초기화하지 않는다.
4. 유효한 이동 조합을 얻으면 새 DOT에 대해 손 자세를 다시 푼다. 기본 `--rounds 2`는
   최초 자세 계산과 위치 갱신 후 재계산까지 포함한다. `--rounds 1`로 고정 DOT에서의
   제약 IK만 시험할 수 있다. 이 경우 별도의 `--output`을 지정하면 결과를 구분하기 쉽다.
5. 모든 단계에서 실제 손 자세로 검증된 조합 중 정적 평형을 만족하는 조합을 우선한다.
   [기존 B 판정](../reachable_dots/README.md)으로 선택한 자세를 다시 검사한다.
   각 DOT 주변 8mm, 국소 표면점 거리 1mm, 패드 전체 거리 ±1mm, 법선 오차 60도,
   나머지 부위 간섭 0.1mm 및 관절·연동 조건을 하나의 공통 손목 자세에서 모두 적용한다.
   임시로 이동시킨 점이나 최적화 종료 코드만으로 성공 처리하지 않는다.

## 결과 읽기

- 기본 경로는 `runs/projected_dots_C_failures`이고 전체 실험은 `runs/projected_dots_C_all`이다.
- `summary.csv`는 시연 ID와 손가락 수로 B와 C를 짝짓는다. `recovered`는 B 실패·C 성공,
  `lost`는 B 성공·C 실패다. 실패군 실험에서는 성공 수를 **364건 기준의 복구율**로 해석한다.
  기존 성공 972건의 C 결과는 전체 실행에서 측정한다.
- `b_penetration_mm`과 `penetration_mm`은 각각 B와 C의 최종 또는 가장 근접한 자세에서
  가장 깊은 관통량이다. 양수로 기록하며 관통이 없으면 0, 자세 탐색 전 탈락하면 빈칸이다.
- `pairs/<물체>/<시연>/<지수>f/selection.json`의 `trials[].starts[].projection`에 각 시도의
  제약 보정 전후 손가락별 부호 거리, 보정 후 남은 관통의 예상 분리 벡터와 함수 평가 수가 있다.
  `remaining_separation_vector_mm`은 후보 생성에 쓰는 추정값이다. 실제 검증된 접촉점은
  성공한 사례의 `pose.npz`에, 이때의 DOT은 `after.npz`에 저장한다.
- `no_verified_pose`는 탐색 범위 내 검증된 자세가 없었다는 뜻이다. 실행 오류는 `errors/`에
  분리하며 모든 사례를 처리한 뒤 `completed.json`을 기록한다.
