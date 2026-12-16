# 영상 자세에서 최종 DOT 생성

`dot-stage1-v1`은 **HaCO D_surface + Position**을 보관한 버전이다. [기준 결과](benchmarks/dot_stage1_v1/report.md)는 보정 후 DOT 생성 1,624/1,624건, 정적 평형 903/1,624건이다. 현재 연구에서는 KP로 초기 DOT을 선정하는 단계와 이후 보정을 분리한다. [충돌 형상 비교](HULL_ABCD.md)는 Position 이전의 좌표를 사용한다. [이전 실험](benchmarks/history/report.md)의 인양 성적은 정착 후에 DOT을 선정한 조건에 해당한다.

1단계는 물체가 움직임을 멈출 때까지 기다리는 절차 없이 모든 손에 같은 규칙을 적용한다. 시연마다 원본 `geometry.npz`, `haco_reference.npz`, `initial_object_pose_world.npy`를 읽는다. 정착한 자세 파일이나 이전에 성공한 DOT 위치가 없어도 생성할 수 있다. 기존 D_surface의 배치 결과는 비교 집계와 `--failed-only` 대상 선정에만 사용한다.

## 입력 준비

프로젝트 루트에서 [설치와 입력](README.md#설치와-입력)을 따라 `.venv`와 손 모델을 준비하고 `.venv/bin/python -m pip install -e '.[experiments]'`로 추가 의존성을 설치한다. 기준 실행은 PyTorch `2.7.1+cpu`와 MuJoCo `3.3.7`을 사용했다. 실행기가 KP 학습 당시의 두 패키지 버전과 모델 해시를 대조한다.

| 입력 | 기본 경로 | 필요한 내용 |
|---|---|---|
| `--batch` | `../VideoContacts2RobotGrasps/runs/hrdex_at_contact_hold_rga4772g` | HRDexDB 시연별 메시, HaCO 관측, 초기 자세 |
| `--reference` | `runs/attention_full` | [K·KP 실험](README.md#기구학과-물리적-안정성-결합--k와-kp)의 `config.json`, `summary.csv`, `models/ranked.json` 및 고정 모델 파일 |
| 기존 결과 | `benchmarks/d_surface_v1` | 저장소에 포함된 설정과 시연별 결과 |

데이터와 가중치는 별도로 준비한다. 집계만 검증할 때는 [공개 CSV 검사](benchmarks/dot_stage1_v1/report.md#검증)를 사용한다.

## 1단계 실행

```bash
bash run_compare.sh dot_stage1 --plan
bash run_compare.sh dot_stage1 --workers 4
```

위 명령은 기본 출력 폴더가 없는 첫 실행을 기준으로 한다. 기존 결과를 보존하며 새로 생성할 때는 `--output runs/dot_stage1_reproduction`처럼 새 경로를 지정한다.

전체는 HRDexDB 시연 406개 × 손 4종으로 1,624건이다. 기존 D_surface에서 배치에 실패한 10개 시연 40건만 먼저 보려면 아래 명령을 사용한다.

```bash
bash run_compare.sh dot_stage1 --failed-only --workers 4
```

| 실행 범위 | 결과 |
|---|---|
| 전체 | `runs/dot_stage1_all/report.md` |
| 이전 실패 사례 | `runs/dot_stage1_failed/report.md` |

실행 전 대상만 확인할 때는 `--plan`, 중단된 실행을 이어갈 때는 같은 명령에 `--resume`을 붙인다. 특정 물체나 손만 선택할 때는 별도 경로를 지정한다.

```bash
bash run_compare.sh dot_stage1 --cases orange/0 frame_oak/3 --fingers 2 3 4 5 \
  --output runs/dot_stage1_orange_frame
```

이전 버전에서 `Can't get attribute 'group'` 오류로 첫 사례 처리 전에 중단했다면 기존 명령에 `--resume`을 붙인다. 실행 범위와 설정이 같고 사례별 파일이 없는 경우에만 이전 설정을 `config.before_spawn_fix.json`에 보관한 뒤 재개한다. 이후 실행 중 오류가 발생하면 실행 폴더의 `run_error.log`에서 예외 기록을 확인할 수 있다.

## 판정과 저장

1. 영상의 물체 방향과 수평 위치를 유지하고 원본 메시 최저점이 탁자 높이에 오도록 수직 이동한다. 기준 자세는 `reference_pose.npy`에 기록한다. MuJoCo는 정적 기하 검사에 사용하고 시간 적분과 손 자세 피팅은 생략한다.
2. 영상 전체의 HaCO 확률과 근접도를 결합한다. 필요한 손가락마다 관측이 있으면 `candidates`로 집계한다. 손가락별 관측 프레임은 달라도 된다.
3. Convex Hull 꼭짓점과 원본 메시 면 표본 2,048개에서 후보를 구성한다. 고정 KP 모델로 하나의 후보 목록에서 조합을 고르고, 표면에서 손가락별 최대 10mm 범위로 두 번까지 위치를 최적화한다. 조합이 없으면 실패 원인을 기록하고 종료한다.
4. 필요한 개수의 DOT이 물체 및 탁자 간섭 검사와 DOT 간격 검사를 통과해 최종 저장된 경우에만 `placed`로 집계한다. 정적 평형 `balanced`는 영상 방향에서 따로 평가한다. 물체가 탁자에서 해당 방향을 유지할 수 있는지는 이 단계에서 판정하지 않는다.

실행 폴더의 `summary.csv`와 `by_hand.csv`에 사례별 결과와 손별 성공 건수·전체 건수를 저장한다. `dots/<물체>/<시연>/<손가락 수>f/selection.json`에는 선정 근거, 최적화 전 좌표와 이동량이 남는다. 성공 시 `targets.npz`에 물체 좌표계의 위치, 법선, 삼각형과 무게중심 좌표, 손가락 대응, 원본 프레임을 저장한다. 입력 오류나 실행 오류는 배치 실패로 집계하지 않는다.

기준 실행은 반지름 4 mm, 법선 방향 보정 한도 2 mm, DOT 중심 간 최소 거리 8 mm를 사용한다. 손가락별 후보는 최대 6개, KP로 평가하는 조합은 최대 24개다. Position으로 선정된 조합의 위치를 조정하는 과정에서 추가로 정적 평형을 계산한다. 각 접촉점에 마찰계수 0.8을 적용하고 정규화 잔차가 10⁻⁶ 이하일 때 평형으로 판정한다.

## 2단계 인양은 별도 실행

저장된 DOT의 [GPU 인양 결과](benchmarks/gpu_lift/README.md)와 [실행 명령](GPU_LIFT.md)을 참고한다. 아래 CPU 경로는 정착 후 인양을 평가한다.

인양 평가가 필요하면 완료된 1단계 폴더를 지정한다. 1단계에서 `--output`을 사용했다면 그 경로를 `--lift-from`에 전달한다.

```bash
bash run_compare.sh dot_stage1 --lift-from runs/dot_stage1_all --workers 4
```

2단계는 같은 사례의 최종 DOT 파일을 검증하고 기존 Hull + ABC의 물리 정착 조건을 적용한다. 정착한 자세에서 기존 접촉점의 충돌과 평형을 다시 검사한다. 이때 물체 좌표계의 접촉점과 법선은 고정한다. 정착에 실패하거나 접촉점이 탁자에 가려지면 해당 단계의 실패로 기록한다. 유효한 조합은 손 자세 피팅과 DOT 인양, 로봇손 전이로 이어진다.

전체 결과는 `runs/dot_stage2_all/report.md`에 저장한다. 1단계의 성공 건수는 이후 정착이나 인양 결과에 따라 바뀌지 않는다. 이전 D_surface + Position의 정착 후 선정 방식과는 기준 자세와 선정 시점이 달라 인양 성공률을 새로 측정해야 한다.
