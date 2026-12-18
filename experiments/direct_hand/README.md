# G 배치에서 로봇손 직접 인양

`runs/surface_workspace_FG_all`의 G 접촉점과 손 자세를 고정한다. 배치된 모든 사례를 대상으로 한다.
정적 평형이나 DOT 인양 결과로 실행 대상을 거르지 않는다. 접근 시 충돌 없는 시작 자세를 구할 수 없으면
`no_clear_start`로 기록하고 손 인양 실패에 포함한다. 이전 DOT 결과가 있으면 집단 구분에만 사용한다.

프로젝트 루트에서 아래 명령을 사용한다. 로봇손 시뮬레이션은 CPU 병렬 실행이다.

```bash
bash run_gpu.sh direct-hand --plan
bash run_gpu.sh direct-hand --workers 6
```

진행 상황은 `bash run_gpu.sh direct-hand --status`로 확인한다.
중단 후에는 `bash run_gpu.sh direct-hand --resume --workers 6`으로 재개한다.
일부 사례만 실행할 때는 별도 경로를 지정한다.

```bash
bash run_gpu.sh direct-hand --cases blue_vase/0 --fingers 3 4 --workers 2 --output runs/direct_vase_34
```

## 힘과 성공 판정

- 물체 질량, 무게중심, 접촉점과 법선을 이용해 3차원 접촉력 QP를 한 번 푼다.
  계획 마찰계수는 0.62이며 각 법선력은 0.15~2.5 N으로 제한한다. 1 N은 정규화 항의 기준이다.
  잔차가 남을 수 있으므로 QP 목표 힘이 실제 지지를 보장하지는 않는다.
- 압착 중 힘을 서서히 늘리고 이후 물체 좌표계의 목표 힘을 유지한다.
  토크와 자세를 함께 제어하며 모든 손에 동일한 α = 0.25를 사용한다. 손목 상승 명령은 10 cm다.
- 초기 탁자 지지와 마지막 0.4초 연속 유지 조건을 확인한다. 높이 8 cm 이상, 물체와 탁자 사이의 힘 0.1 N 미만,
  손과 탁자 사이의 힘 0.05 N 미만, 손의 수직 지지력은 무게의 50% 이상이어야 한다.
  엄격 판정은 동작 유효성과 물체 관통 여부도 검사한다.
- 기존 실험과는 힘의 출처도 달라진다. 기존 DOT 성공 집단의 동일 사례 비교와 기존 DOT 실패 집단의 손 성공률을 함께 본다.

## 결과

`runs/direct_hand_G/comparison.md`와 `comparison.csv`에서 전체 계획 수, 배치 수, 판정 수를 함께 확인한다.
CSV의 `work` 폴더에 평가가 끝난 손의 `native.npz`가 있다. `target_world_n`은 계획한 손가락별 힘이며
`hand_force_world_n`은 로봇손이 물체에 가한 실제 합력이다. `target_moment_world_nm`과
`hand_moment_world_nm`은 무게중심 기준 목표 및 실측 모멘트다. 단위는 각각 N과 N·m다.
