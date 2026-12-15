# TactoHand 접촉 추정 비교

기존 HACO 실험과 실행 파일, 추론용 Python 환경, 모델 파일, 결과 디렉터리를 분리했다. 기존 HRDexDB 영상과 물체 형상, 정착 자세, KP 모델, 제어 조건을 읽기 전용으로 공유한다. 영상은 로컬에서 처리한다.

## 실행

프로젝트 루트에서 실행한다. 이 비교 실험은 HaCO 기반 DOT 생성에 필요한 설치 단계와 독립적이다.

```bash
bash run_tactohand.sh setup
bash run_tactohand.sh run --pilot --workers 3
bash run_tactohand.sh run --workers 4
```

첫 명령으로 설치한 뒤 파일럿과 전체 실행 중 원하는 범위를 선택한다. 파일럿은 기존 12개 실패 사례에서 TactoHand 세 조건을 적용하므로 36건이다. 전체 실험은 94종 물체, 406개 시연과 네 손을 조합한 방식별 1,624건이다. 이 중 정착 실패 56건을 분모에 포함하고 나머지 1,568건에 세 조건을 적용한다. 새로 평가할 조합은 4,704건이다. DOT 인양에 성공한 건에만 로봇손 인양을 시도한다.

- `setup`은 [공식 소스](https://github.com/BeingBeyond/Tactohand/tree/ab4b950590f52ada876d60ef2cedbb45c2f7d28d)를 확인하고 uv로 Python 3.11과 PyTorch 2.10 CUDA 12.8 환경을 준비한다. [모델과 설정](https://huggingface.co/zhenqis123/TactoHand/tree/64fd5067d44959d990ad260d4a164e9366ee0bfd)을 내려받고 SHA-256을 검증한다. 가중치는 약 5.75 GB이며 CUDA 패키지 용량은 별도다. 중단된 다운로드는 같은 명령으로 이어간다.
- `plan`은 입력과 평가 대상 수만 확인한다. 모델 설치 전에도 사용할 수 있다.
- `predict`는 GPU에서 접촉 확률만 저장한다. `run`은 누락된 영상 예측 후 기존 프로젝트 환경에서 KP와 MuJoCo 평가를 수행한다. `--workers`는 CPU 평가 병렬 수다. 중단되면 같은 명령을 다시 실행한다.
- `run --targets-only`는 DOT 배치와 정적 평형만 평가한다. 파일럿이나 배치 전용 실행 후 전체 실행 시 영상 예측을 재사용하며, 손별 시뮬레이션 결과는 범위별로 별도 보관한다.
- `report`는 완료된 결과만 다시 집계한다. `--pilot` 또는 `--targets-only`를 사용했다면 같은 옵션을 붙인다. 기존 HACO C와 D가 아직 진행 중인 경우 HACO 6mm와 TactoHand 세 조건만 표시한다. 기존 실험이 끝나면 `bash run_tactohand.sh report`로 두 조건을 추가한다.

## 비교 조건

| 조건 | HACO | TactoHand | 사람 손 접촉 후보 |
|---|---|---|---|
| 기본 | HACO_6mm | TH_6mm | 동일 프레임과 정점에서 접촉 확률 0.52 이상 및 기존 6 mm 기하 마스크 |
| 표면 투영 | HACO_C | TH_C | 접촉 확률 0.52 이상인 정점을 물체의 충돌 표면에 투영 |
| 연속 결합 | HACO_D | TH_D | 접촉 확률과 기존 형상 기반 근접도의 평균이 0.30 이상인 정점, 후보 순위에도 신뢰도 반영 |

TactoHand는 [공식 추론 문서](https://github.com/BeingBeyond/Tactohand/blob/public-preview/docs/usage.md)의 기본 임계값 0.5에서 기존 HACO와 동일한 0.52로 맞췄다. D는 이 임계값을 적용하지 않는다. 거리와 힘의 모델 출력은 사용하지 않는다. 기존 HACO는 손 중심 크롭, TactoHand는 전체 RGB 프레임을 각 모델의 입력으로 사용한다. 비교 단위는 전처리를 포함한 추정기다.

원본 30fps 영상을 프레임 번호가 0, 1, 2로 시작하는 세 개의 10Hz 시퀀스로 나눈다. 각 시퀀스에서 32프레임 창을 절반씩 겹쳐 평가하며, 겹친 프레임은 창의 중앙에 가까운 예측을 선택한다. 오른손 확률은 공식 구현과 같이 손의 접촉 확률과 정점별 조건부 확률을 곱해 얻는다. 원본 순서대로 합치면 각 시연의 모든 프레임에 대해 778개 확률이 생긴다. 원본 영상 해시, 프레임 수, 프레임 ID, MANO 정점 순서 표기를 검사한다.

## 파일 위치

| 용도 | 경로 |
|---|---|
| 추론 환경 | `~/.local/share/iros2027/tactohand-venv` |
| 공식 소스 | `.cache/tactohand/upstream` |
| 모델 | `checkpoints/tactohand/` |
| 영상별 확률 | `runs/tactohand_v1/contacts/<물체>/<시연>/tactohand.npz` |
| 파일럿 | `runs/tactohand_v1/pilot_full/` |
| 전체 | `runs/tactohand_v1/all_full/` |
| 배치와 평형만 | `runs/tactohand_v1/pilot_targets/` 또는 `runs/tactohand_v1/all_targets/` |

각 평가 폴더의 `report.md`에 성공 건수/전체 건수, 비율, 동일 조합의 성공 유지·손실·추가 건수를 기록한다. `summary.csv`는 사례별 기록, `by_hand.csv`는 손별 통계, `paired.csv`는 조건별 비교다. `TH_6mm`, `TH_C`, `TH_D` 아래에 새 평가 기록만 저장한다. HACO 결과는 기존 경로에서 읽는다.
