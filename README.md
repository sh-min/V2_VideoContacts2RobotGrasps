# VideoContacts2RobotGrasps

**From Video Contacts to Robot Grasps** · 사람손 영상을 로봇손으로 변환하고, 영상에서 관찰한 손끝 접촉으로 물체를 들어 올릴 수 있는지 MuJoCo에서 확인하는 연구 코드다.

손가락마다 두 위치를 구분한다. **손가락 dot**은 로봇 손끝 패드 안쪽에 고정된 점으로 손가락과 함께 움직인다. **목표 dot**은 같은 영상에서 얻은 물체 표면의 점으로 물체와 함께 움직인다. 두 위치는 손가락 이름으로 대응시키며, 물체 쪽 목표는 합성 영상에서 추정한 기하학적 참조다. 실제 접촉 여부는 시뮬레이션에서 하중을 측정해 판정한다.

## 단계별 코드

| 단계 | 입력 → 출력 | 구현 |
| --- | --- | --- |
| 1. 사람손 → 로봇손 | HRDexDB 시연, MANO, 카메라 보정 → 원래 프레임 번호가 붙은 손목·관절 궤적과 물체 메시 | [영상 리타게팅](video_grasps/stage01_retarget) |
| 2. 로봇 손끝 dot | 변환된 관절 궤적과 같은 손 모델 → 프레임별 패드 안쪽 중심과 방향 | [패드 모델과 FK](video_grasps/stage02_fingertips/pads.py) |
| 3. 물체 표면 목표 | 같은 프레임의 손끝 dot과 로봇 렌더링용 메시 → 손가락별 표면점, 법선, 삼각형 ID, 무게중심 좌표, 로봇 쪽 대응점과 간격 | [표면 목표 추출](video_grasps/stage03_surface_targets/targets.py) |
| 4. 벌림·접근 | 현재 손끝, 참조 궤적, 목표점 → 손가락별 벌림 조절과 손목·관절 명령 | [접근 정책과 PPO](video_grasps/stage04_approach), [공통 보상](video_grasps/stage04_approach/reward.py), [도달 가능한 궤적 계산](video_grasps/stage04_approach/workspace.py) |
| 5. dot 인양 | 자유 물체와 힘 제한이 있는 손끝 대역 → 실제 하중, 테이블 이탈, 인양 높이와 연속 유지 시간 | [물리 장면](video_grasps/stage05_lift/scene.py), [인양 관측 및 전달](video_grasps/stage05_lift/episode.py) |
| 6. 로봇손 최종 평가 | 접근부터 성공한 dot의 실측 궤적 → 원래 손의 관절·손목 명령 → 같은 물체를 든 결과 | [구속된 역기구학](video_grasps/kinematics.py), [네이티브 손 재생](video_grasps/stage06_robot_hand/replay.py) |

Robotiq 2F-85(2지), Shadow DEX-EE(3지), LEAP(4지), Shadow Hand(5지)의 원래 관절·액추에이터 구성을 사용한다. Stage 3에서 사용할 손가락을 선택하면 그 이름과 순서가 이후 단계까지 유지된다. 좌표 단위는 m, 힘은 N, 시간은 s다.

## 설치와 시연 준비

Python 3.10 또는 3.11에서 저장소 루트의 패키지를 설치한다. 접근 정책을 사용할 때는 PyTorch가 포함된 선택 의존성을 설치한다.

```bash
python -m pip install -e '.[policy]'
```

Stage 1은 같은 연구의 공개 모듈을 특정 커밋에 고정해 사용한다. 원본 시연과 MANO 파라미터를 준비하고, 해당 모듈의 안내에 따라 네이티브 손 모델을 준비한다. 입력 영상 렌더링에는 상위 모듈의 video 의존성이 추가로 필요하다. [리타게팅 코드와 데이터·모델 준비 방법](https://github.com/sh-min/ContactGuidedGraspRetargeting/tree/1235904d6c94ade0f5eb549a07570270e58a9be3)

## 영상에서 목표점까지

아래 환경변수는 사용하는 시연에 맞춰 지정한다. `FRAME`은 원본 시연의 프레임 ID다. `PAD_MM`은 렌더링용 손끝 메시에서 관찰할 패드 중심 주변 반경(mm)이며 파지 중 손가락 벌림을 정하는 값과 용도가 다르다.

```bash
python -m video_grasps.stage01_retarget plan --hand "$HAND" --processed "$CLIP" --episode "$EPISODE" --mano-model "$MANO" --output "$RUN" --stop-after retarget
python -m video_grasps.stage01_retarget run --hand "$HAND" --processed "$CLIP" --episode "$EPISODE" --mano-model "$MANO" --output "$RUN" --stop-after retarget
python -m video_grasps.stage02_fingertips --run "$RUN" --output "$RUN/fingertips.npz"
python -m video_grasps.stage03_surface_targets --run "$RUN" --dots "$RUN/fingertips.npz" --frame "$FRAME" --pad-neighborhood-mm "$PAD_MM" --output "$RUN/targets.npz"
```

### DexEE 합성 영상의 손목 방향

3지 DexEE는 원본 사람 손에서 엄지·검지·중지의 손끝 중심, 손목, 검지·중지의 손가락 뿌리를 읽는다. 손목에서 손끝으로 향하는 방향과 손가락 뿌리에서 손끝으로 향하는 방향에 같은 각도 가중치를 준다. 로봇에서는 중립 자세의 손끝·손가락 뿌리·장착부를 기준으로 같은 두 방향을 계산한다. 각 영상 프레임에서 사람 관절로 손목 방향을 먼저 정하고, 그 방향을 유지하며 로봇 손가락과 손목 위치를 맞춘다. 손가락 뿌리의 좌우 순서로 손의 비틀림을 정한다. 따라서 원본 시연과 카메라 시점에 따라 화면에 나타나는 방향이 달라진다.

첫 프레임은 영상 시작 자세에 맞춘다. 그 다음부터 손가락별 명령은 DexEE 모델의 PID 목표 변화율(`slewmax`)과 실제 프레임 간격을 따른다. 손을 굽혀도 접촉점에 닿을 수 있도록 손목 위치 보정은 이전 프레임에서 이어서 구한다.

접근 중에는 엄지·검지·중지 각각의 연속된 세 마디가 이루는 두 각도도 맞춘다. 사람과 로봇의 마디 길이가 달라도 비교할 수 있게 3D 각도를 사용한다. DexEE 쪽은 관절축으로 굽힘 방향을 구하고, 사람 쪽은 MANO 관절에서 굽힘의 크기를 추정한다. 10°까지의 차이는 허용한다. 각 손가락의 가중치는 원본 시연에서 그 손가락 표면과 물체 사이의 거리로 정한다. 접촉 판정 거리부터 사람 손가락 길이의 절반만큼 떨어진 구간에서 0에서 1까지 부드럽게 커진다. 손가락별 접촉 표시가 있는 동안 굽힘 비용은 0이고, 손을 떼면 다시 거리에 따라 적용된다. `trajectory.npz`의 `shape_reference_weights`에서 프레임별 가중치를 확인할 수 있다.

접촉이 표시된 프레임에서는 각 손가락의 **끝마디 안쪽 센서 패드**가 시연의 물체 접촉 영역에 가까워지도록 관절을 맞춘다. Stage 2와 같은 패드 중심과 안쪽 방향을 사용하고, 센서 메시에서 안쪽을 향하는 표면을 여러 점으로 샘플링한다. 물체 표면 방향을 구할 수 있으면 패드가 그 면을 마주보도록 하며, 표면을 따른 3 mm 이내의 위치 차이는 허용한다. 표면에 수직인 간격에는 계속 비용을 준다. 손가락 전체 표면은 물체 관통 검사에 쓴다. 이 설정은 `native_retarget_report.json`의 `contact_objective`에 기록된다.

DexEE는 서로 다른 손가락의 충돌 형상과 영상에 그리는 각 부품의 볼록 껍질 사이에 **1 mm 간격**을 두고 관절 자세를 맞춘다. 이 값은 손가락과 물체 사이의 허용 간격과 독립적이다. 시간 평활화가 간격이나 액추에이터 속도 조건을 위반하면 검사를 통과하는 원래 자세 쪽으로 조정한다. `native_retarget_report.json`의 `self_collision`에 저장 프레임의 최소 간격과 관통 깊이를 기록한다. 거리 조회는 2 mm에서 잘리므로 `min_capped_distance_mm_by_pair`의 2는 ‘2 mm 이상’을 뜻한다.

저장된 자세에서 실제 외형 메시의 삼각형 교차도 별도로 검사할 수 있다. Coal이 설치된 영상용 Python에서 아래 명령을 실행한다. `intersecting_frames`는 서로 다른 손가락의 외형이 교차한 원본 프레임 수다. 이 수치는 저장된 각 영상 프레임의 관절 자세를 기준으로 한다.

```bash
"$CGR_IMAGE_PYTHON" -B video_grasps/stage01_retarget/visual_collision.py --run "$NEW" --output "$NEW/visual_self_collision.json"
```

기존 변환 폴더에 `geometry.npz`와 `geometry_report.json`이 있으면 측정한 사람 관절과 물체 기하를 재사용할 수 있다. `OLD`는 기존 변환 폴더, `NEW`는 새 출력 폴더다. 아래 예시에서 `BASELINE`은 **원본 프레임 0부터** 시작하는 기존 합성 영상이다. 기존 영상이 원본의 일부만 담고 있으면 `--baseline`을 생략한다. 측정 자료를 옮겼다면 `--processed`와 `--camera-calibration`으로 경로를 지정한다.

```bash
python -m video_grasps.stage01_retarget refit --source "$OLD" --output "$NEW" --render --baseline "$BASELINE"
```

수정된 합성은 `mesh_depth.mp4`에, 원본·기존·수정본 비교는 `comparison.mp4`에 저장된다. `native_retarget_report.json`의 `wrist_metrics`에는 최종 관절 자세에서 측정한 손목 각도와 손가락 뿌리의 화면상 위치가 담긴다. `robot_knuckles_minus_tips_v_px`가 음수면 검지·중지에 대응하는 두 로봇 손가락 뿌리의 중점이 세 손끝 중심보다 화면 위에 있다. 같은 보고서의 `motion`에는 카메라 움직임을 제외한 손목 회전(°), 프레임마다 가장 크게 변한 관절각(°), 손목 좌표계에서 측정한 각 손끝 이동량(mm)의 95백분위와 최댓값이 기록된다. `mean_fitted_tip_error_mm`로 사람의 세 손끝과 로봇이 맞춘 손끝 사이의 평균 거리도 확인할 수 있다. 이후 Stage 2와 3을 실행할 때는 `RUN="$NEW"`로 지정해 바뀐 손 자세에서 접촉점을 다시 구한다.

Stage 2는 `pad_centers_object_m`와 `pad_normals_object`를 `(프레임, 손가락, 3)` 배열로 저장한다. Stage 3은 프레임 하나에서 패드 안쪽을 향하는 로봇 표면 샘플을 원래 물체 삼각형에 대응시킨다. `--fingers F0 F2`처럼 활성 손가락을 지정할 수 있다. 로봇 표면 샘플과 물체 삼각형 사이에 허용하는 최대 거리는 기본 2 mm이며 `--max-gap-mm`으로 조정할 수 있다. 한 손가락이라도 조건을 만족하지 않으면 그 이름을 반환하며, 다른 프레임의 점으로 채우지 않는다. `gap_m`과 `robot_point_object`로 각 대응의 근거를 확인할 수 있다.

한 프레임을 고르기 어려우면 같은 궤적 전체에서 모든 활성 손가락의 표면 대응점이 관찰된 프레임을 찾을 수 있다. 아래 명령은 지정한 프레임에 가까운 순서로 검사하고, 거리가 같으면 앞선 프레임을 선택한다. 패드 중심에서 원래 물체 메시까지의 거리는 검색 범위를 좁히는 데 쓰고, 최종 대응점에는 위 단일 프레임 추출과 같은 기준을 적용한다.

```bash
python -m video_grasps.stage03_surface_targets scan --run "$RUN" --dots "$RUN/fingertips.npz" \
  --preferred-frame "$FRAME" --pad-neighborhood-mm "$PAD_MM" \
  --report "$RUN/contact_scan.json" --output "$RUN/targets_from_scan.npz"
```

보고서의 `selected_frame`에는 모든 손가락의 대응점을 얻은 원본 프레임 번호가 담긴다. 조건을 충족하는 프레임이 없으면 값은 `null`이며, CLI는 검사 결과만 저장하고 종료 코드 3을 반환한다. 이때 Stage 2의 손끝 좌표는 그대로 사용할 수 있다.

같은 시연의 기존 DexEE 결과(`OLD_FIT`)와 손끝 패드로 맞춘 결과(`NEW`)는 아래 두 명령으로 비교한다. 첫 번째 보고서는 손가락별로 물체 메시의 2 mm 이내에 처음 들어온 표면 부위와 프레임을 기록한다. 한 프레임에서 여러 부위가 함께 관찰되면 그 순서는 알 수 없다. 두 번째 보고서는 세 손끝에 동시에 Stage 3 대응점이 생긴 모든 프레임을 세고, 새로 통과하거나 탈락한 프레임 번호를 기록한다. 두 검사 모두 저장된 자세와 메시를 사용한다. 하중을 받으며 물체를 들었는지는 이후 물리 평가에서 측정한다.

```bash
python -m video_grasps.stage01_retarget.first_touch --baseline "$OLD_FIT" --candidate "$NEW" --pad-neighborhood-mm 20 --max-gap-mm 2 --output "$NEW/first_touch.json"
python -m video_grasps.stage03_surface_targets.compare_pads --baseline "$OLD_FIT" --candidate "$NEW" --pad-neighborhood-mm 20 --max-gap-mm 2 --inspect-frame 100 --output "$NEW/pad_comparison.json"
```

접근 자세를 비교할 때는 `OLD_FIT`에 이전 손끝 패드 방식으로 합성한 결과를 지정한다. 아래 명령은 각 손가락에 첫 접촉 표시가 생기기 전까지의 평균 굽힘 오차와 손끝 위치 오차를 함께 기록한다. 지정한 프레임에서는 사람·기존 로봇·수정 로봇의 두 마디 굽힘 크기(°)도 출력한다.

```bash
python -m video_grasps.stage01_retarget.compare_shape --baseline "$OLD_FIT" --candidate "$NEW" --inspect-frame 43 --output "$NEW/shape_comparison.json"
```

HaCO를 사용한 비교에서는 원본 MANO 오른손 정점 778개의 프레임별 확률을 `haco_reference.npz`로 제공한다. 측정 자료와 같은 `source_frame_ids`와 `geometry_sha256`, `probabilities` 배열이 필요하다. 확률 기준은 `min_probability`, 선택 필터는 `contact_mask`로 지정할 수 있다. 선택된 정점을 측정한 물체 메시의 삼각형에 연결하고, 카메라 광선에서 앞면과 가려진 면을 식별한다. 자세 비용은 로봇 패드가 지정된 영역 가까이에서 표면의 바깥쪽에 머물고 그 면을 마주 보도록 유도한다. 손목은 시연 가이드 주변에서 로컬 회전 벡터 성분당 최대 12°까지 조정할 수 있다.

```bash
python -m video_grasps.stage01_retarget refit --source "$OLD" --output "$NEW" --render \
  --baseline "$BASELINE" --haco-reference "$HACO"
python -m video_grasps.stage01_retarget.haco_audit --run "$OLD_FIT" \
  --reference "$NEW/haco_reference.npz" --output "$NEW/haco_baseline_audit.json"
```

`haco_contact_audit.json`에는 접촉 목표의 삼각형과 가림 분류가 기록된다. 패드 표본이 물체 표면 2 mm 이내, 지정 영역 5 mm 이내에 있고 방향과 가림 판정도 맞으면 대응을 기록한다. `digit_summary`의 손가락별 도달 수와 `simultaneous_witness_frames`를 같은 기준으로 검사한 기존 결과와 비교할 수 있다.

#### HaCO와 Net1·Net2 목표의 정적 비교

완료된 HaCO 합성과 같은 원본 프레임의 Net1·Net2 후보를 사용한다. HaCO 직접 조건은 손가락별 후보를 대표하는 측정 표면점을 고른다. 네트워크 조건은 HaCO 영역에서 12 mm 이내에 있고 같은 면을 향하는 후보만 쓴다. 각 후보에서 같은 MuJoCo 기구학을 사용해 **한 손목과 12개 관절 명령**을 함께 구한다. 물체는 측정 자세에 고정하고, 테이블 높이는 영상 첫 1초에 기록된 물체 밑면의 중앙값으로 계산한다. 목적함수는 가장 맞지 않는 패드의 오차를 줄인다.

```bash
python -m video_grasps.stage01_retarget.compare_condex_alignment \
  --run "$HACO_FIT" --frame 78 --candidates "$NETWORK_PROPOSALS" --output "$RESULT"
```

후보 NPZ에는 `source_frame_id`, `geometry_sha256`, `reference_sha256`, `native_finger_names`와 `points_object`, `normals_object`, `triangle_ids`가 필요하다. 순서는 F0, F1, F2이고 좌표는 물체 기준 미터, 법선은 표면 바깥 방향이다. `alignment_report.json`에는 목표면을 맞춘 패드 수, 패드별 오차, 관절 범위 여유, 손가락·물체·테이블 사이 간격이 저장된다. 이 평가는 접촉을 시작할 수 있는 한 자세의 기하학적 검사다.

## 접근 정책과 인양 검증

[접근 정책](video_grasps/stage04_approach/policy.py)은 손목·액추에이터 출력을 내고, 각 손가락에 같은 신경망을 적용해 벌림 조정값을 낸다. 입력 끝에는 원래 손가락 순서대로 목표까지의 변위, 참조와 목표의 차이, 제어 목표까지의 변위, 닫힘 정도가 들어간다. 변위는 물체 반경으로 정규화한다. `project_approach`는 원하는 dot들을 하나의 손목과 관절 구성으로 함께 맞추고, 도달한 좌표와 잔여 오차를 돌려준다. 관절 범위와 속도는 이 단계에서, 물체·테이블과의 실제 접촉은 물리 장면에서 확인한다.

2~5지는 같은 보상 함수를 쓴다. `AssignedPadReward`는 손가락별 거리와 지정한 위치에서 측정한 접촉력을 받아 평균과 가장 약한 손가락의 점수를 함께 계산한다. 목표 반경 안에서는 더 밀어도 위치 점수가 늘지 않는다. 모든 손가락이 맞닿아 물체를 들어 올린 상태의 유지 시간은 보상하고 과도한 힘에는 비용을 준다. `ApproachProgressReward`는 로봇 영상의 참조 궤적에 가까워진 정도를 측정하며, `ApproachRewardSettings.weight`로 학습이 진행될수록 이 항의 가중치를 줄일 수 있다. [공통 보상 구현](video_grasps/stage04_approach/reward.py)

학습 환경이 관측·행동·보상을 수집하면 PPO 업데이트에 전달한다. 4·5단계는 라이브러리로 호출하며, 물리 측정값과 보상을 잇는 부분, dot의 힘 제어기와 데이터 수집 루프는 호출자가 제공한다. [PPO 업데이트](video_grasps/stage04_approach/ppo.py)

Stage 5는 같은 평가식을 두 초기 조건에 적용한다.

- `at_targets`는 손끝 대역을 목표점에 둔 상태에서 인양 가능성을 검사한다.
- `from_approach`는 실제 초기 손 자세에서 벌림, 접근, 닫기, 인양, 유지까지 한 물리 상태를 이어간다. Stage 6은 이 조건의 최종 성공을 입력으로 받는다.

준비한 MuJoCo 장면이 있으면 그대로 사용한다. 새 장면은 Stage 1의 물체 메시와 같은 로봇손에서 만들 수 있다. 테이블 높이와 물체 질량·마찰은 실험자가 지정한다. 아래는 Bash 예시이며 `OBJECT_FRICTION`, `SUPPORT_FRICTION`은 각각 미끄럼·비틀림·구름 마찰 계수 세 개를 담은 배열이다. 물체 충돌에는 메시의 볼록 껍질을 쓰고, 영상 표면 목표는 원래 삼각형에 유지한다. [공유 장면 생성](video_grasps/stage05_lift/tabletop.py)

```bash
python -m video_grasps.stage05_lift --run "$RUN" --output "$PREPARED" \
  --object-mass-kg "$MASS_KG" --object-friction "${OBJECT_FRICTION[@]}" \
  --support-friction "${SUPPORT_FRICTION[@]}" --table-z-m "$TABLE_Z_M" --timestep-s "$DT_S"
```

`DotScene`은 같은 장면의 테이블·물체를 읽어 독립적인 XYZ 구형 대역을 구성한다. 반경, 질량, 마찰, 손가락별 최대 힘은 호출 시 지정한다. 4단계에서 관절 범위 안으로 투영한 명령을 주어도 접촉 중에는 대역의 실측 위치가 달라질 수 있다. 6단계에서 이 실측 궤적을 원래 손으로 재생한다. 유한 면적 패드를 구성한 기존 dot 장면도 `DotLiftObserver`로 관측할 수 있다. `pad_points_local_m`은 각 대역의 몸체 좌표계에서 **로봇 패드의 대표점에 대응하는 물리점**이다. 중심과 접촉면 사이에 오프셋이 있으면 이를 명시한다.

```python
from video_grasps.stage05_lift import DotLiftObserver

# scene.reset(...) 직후, targets는 Stage 3 NPZ에서 읽은 배열이다.
observer = DotLiftObserver(scene.model, scene.data, targets, support_vertices,
                           start_mode="from_approach", pad_points_local_m=probe_material_points)
observer.observe("settle")
for phase, forces_world_n in controller_steps:
    scene.step(forces_world_n)
    observer.observe(phase)
result = observer.evidence.report()
if result["success"]:
    observer.save_for_robot_hand("runs/dot_episode.npz", initial_wrist_world=start_wrist,
                                 initial_native_controls=start_controls)
```

매 물리 스텝에서 테이블 반력, 목표 주변의 하중 중심, 각 손가락이 부담한 힘, 물체 바닥의 상승량을 확인한다. 기본 인양 기준은 8 cm 이상과 최종 연속 유지 0.4초다. 목표점에서 시작한 결과와 접근부터 시작한 결과는 따로 기록한다.

## 네이티브 로봇손으로 평가

```bash
python -m video_grasps.stage06_robot_hand --run "$RUN" --episode runs/dot_episode.npz --config "$SCENE_CONFIG"
```

`SCENE_CONFIG`는 준비된 MuJoCo 장면을 가리키는 JSON이다. `prepared`는 설정 파일 기준으로 `scene.xml`을 담은 디렉터리, `embodiment`는 Stage 1의 손 ID다. 나머지 필드는 실험에서 사용할 손목 제어기의 `wrist_position_kp`, `wrist_position_kd`, `wrist_rotation_kp`, `wrist_rotation_kd`, `wrist_force_limit_n`, `wrist_torque_limit_nm`이다. 장면에는 원래 네이티브 손, 자유 관절 `robot_free`와 `object_free`, 몸체 `robot_root`와 `object`, 수평 `support_surface`와 `object_collision`이 있어야 한다. 구형 dot 장면과 네이티브 손 장면의 물체 충돌 메시·질량·테이블이 일치하는지 검사한다.

`trajectory_fit`은 손끝 추적 오차를, `native_lift.success`는 실제 손가락의 지정 접촉으로 물체를 들고 유지했는지를 나타낸다. 네이티브 평가는 MuJoCo 시뮬레이션이다.

## 검증

```bash
python -m unittest discover -s tests -v
```

손 모델까지 준비했다면 `CGR_MODEL_DIR`를 설정해 네 손의 실제 패드 바인딩 검사도 함께 실행한다.
