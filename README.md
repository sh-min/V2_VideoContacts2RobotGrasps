# Video Contacts to Robot Grasps

사람의 파지 영상에서 로봇 손끝의 접촉 위치를 추정하고, 가상 손끝이 물체에 전달한 힘을 MuJoCo의 LEAP Hand에 적용한다. 현재 기준 실험은 **4지 LEAP Hand의 첫 접촉 기반 힘 제어**다.

접촉점은 손가락을 안내한다. 손가락이 물체에 닿으면 실제 지문면이 닿은 위치에서 힘을 제어한다. 손목은 미리 계산한 파지 자세 근처에서 출발하며, 벌린 손가락을 닫고 물체를 들어 올린다. 카메라에서 본 전체 팔 동작을 재현하는 실험과는 범위가 다르다.

## 처리 단계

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

레몬 한 시연에서 마지막 상승량은 약 9.84 cm, 유지 시간은 0.848초였다. 물리 인양은 성공했다. 0.884초에 손–물체 간격이 약 −0.024 mm로 측정돼 엄격 판정은 실패했다. 이 사례에서 유지 구간 내내 네 손가락이 모두 닿았다. 다른 물체의 성공률은 아직 평가하지 않았다.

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
