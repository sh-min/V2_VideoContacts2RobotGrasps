# G 접촉점으로 DOT 인양과 로봇손 전이 검증

[배치 실험 G](../surface_workspace/README.md)의 정적 자세를 실제 접촉 동역학에서 평가한다.
대상은 MuJoCo의 Robotiq 2F-85, Wonik Allegro Hand V5 3F, LEAP 4F, Shadow 5F다.
물리 장비로 명령을 전송하지 않는다.

## 실행

저장소 루트에서 [GPU 환경](../../GPU_LIFT.md)과 G 결과, I의 측정 질량 장면 및 로봇 모델을 사용한다.
입력 검사는 시뮬레이션과 출력 생성을 생략한다.

```bash
cd /media/robin/shMin/IROS2027
bash run_gpu.sh surface-lift --plan
```

세 시연에서 네 손을 먼저 확인하려면 별도 디렉터리를 지정한다. 이 12건은 G 배치에 성공한 예시로 선택했다.
전체 비율은 아래 전체 실행에서 확인한다.

```bash
bash run_gpu.sh surface-lift --cases apple/0 banana/0 attached_container/0 \
  --workers 6 --output runs/surface_lift_G_small
```

전체 실행, 진행 확인, 중단 후 재개는 필요에 따라 각각 실행한다.
소규모 실험은 상태 확인과 재개 시에도 같은 `--output`을 지정한다.

```bash
bash run_gpu.sh surface-lift --workers 6
bash run_gpu.sh surface-lift --status
bash run_gpu.sh surface-lift --resume --workers 6
```

## 무엇을 고정하는가

1. `runs/surface_workspace_FG_all/G/pairs`에서 각 사례의 `after.npz`와 `pose.npz`를 읽고
   입력 설정, 파일 해시, 시연과 손, 질량과 물체 자세를 검증한다. F의 결과는 사용하지 않는다.
   현재 1,336건 중 1,281건에 검증된 G 자세가 있다. 배치 실패 54건은 전체 파이프라인 실패로 집계한다.
   `spray_bottle/5` 2지의 배치 오류 1건은 전체 분모에 남겨 두고 판정은 비워 둔다.
   결과와 오류 로그가 모두 없는 입력은 계산 도중일 수 있어 중단한다.
2. 정적 평형을 만족한 743건과 미충족 538건에 같은 인양 절차를 적용한다.
   I의 CoACD 충돌체, 질량, 테이블 높이, 압착력 기준 1 N과 목표 인양 속도 기준 감쇠를 유지한다.
   각 G 조합에서 접촉력 QP를 한 번 풀고 GPU에서 DOT 인양을 새로 수행한다.
3. DOT 인양에 성공하면 해당 궤적의 손가락별 측정 접촉력을 CPU 로봇손 제어에 사용한다.
   G에서 검증한 닫힌 손목 자세와 모터 목표를 고정하고, 손을 벌린 시작 자세와 접근 높이만 계산한다.
   시작점과 중간 15개 지점의 간섭을 확인한다. 접근을 찾지 못하면 `no_clear_start`로 기록한다.
   실제 동작은 접촉과 미끄러짐을 포함한 MuJoCo 시뮬레이션에서 측정한다.
4. J와 동일하게 Torque + Posture의 α는 0.25, 제어 주기당 물리 적분은 8회다.
   제어기는 측정 접촉력을 관절 토크로 변환한다. 물체 중심에 대한 모멘트는 목표와 실제값의 오차를 기록한다.
   I·J와 비교할 때 DOT 위치, 닫힌 손 자세와 접근 방식이 함께 바뀐다는 점을 고려한다.

## 결과 읽기

- `runs/surface_lift_G/comparison.md`에서 전체와 손별 성공 건수, 정적 평형별 결과,
  [기존 I·J](../../benchmarks/contact_studies/README.md)와 공통 판정 사례의 성공 유지·복구·탈락 건수를 확인한다.
  인양 도달 높이는 3·5·8 cm로 구분하며, 최종 성공은 8 cm 이상에서 마지막 0.4초 동안 지지 조건을 만족해야 한다.
- `comparison.csv`의 `G_dot`과 `G_both`는 누적 판정이다. `dot_gpu`와 `hand_cpu`는 각 단계의 결과다.
  최초 접촉 누락, 상승 직전 접촉 수, 합력 및 모멘트 오차, 최대 상승량을 함께 기록한다.
  손의 전이율은 두 단계 모두 성공한 건수를 DOT 인양 성공 건수로 나눈다.
- `dot/pairs`와 `hand/pairs`의 결과를 개별적으로 저장한다. 중단 후에는 성공한 DOT 궤적을 재사용해
  누락된 손 평가부터 이어간다. 실행 오류가 난 단계도 재시도한다. 입력이나 코드가 변경되면 별도 출력을 사용한다.
  `completed.json`은 검증된 G 배치 전부의 후속 평가가 끝났음을 뜻하며, 기존 배치 오류 건수는 별도로 남긴다.
