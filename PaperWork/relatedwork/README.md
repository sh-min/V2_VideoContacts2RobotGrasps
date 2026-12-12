# 사람 영상에서 로봇 파지로 이어지는 접촉과 힘 연구

**먼저 읽을 세 편**　[10 CARD](https://arxiv.org/abs/2610.36539)에서 영상 기반 힘 목표와 촉각 추종을, [08 Hazard 등](https://doi.org/10.1142/S0219843619500294)에서 자유 접촉 최적화를, [11 ReForce](https://arxiv.org/abs/2608.15560)에서 같은 참조를 쓰는 제어기 비교를 확인한다.

**제안 질문**　주어진 손과 물체에서 가상 손끝으로 먼저 인양한 뒤 그때 물체가 받은 힘을 로봇손의 첫 유효 접촉 부위에서 추종하면, 정적 평형으로 정한 힘이나 전체 손 직접 탐색보다 유리한가?

**주장 범위**　사람 힘을 계측하지 않는 방식, 손가락별 힘 추종, 손과 분리된 접촉 계획 모두 선례가 있다. 후보 기여는 가상 인양에서 얻은 시간별 힘과 첫 접촉 부위의 결합이 언제 유효한지 검증하는 것이다. 현재 우위나 최초성을 전제하지 않는다.

[검색용 HTML](reading_guide.html) · [인쇄용 PDF](reading_guide.pdf) · [BibTeX](references.bib) · [발표 자료](../Presentation/research_proposal.pdf)

## 문헌 찾아보기

| 번호 | 연구 | 핵심 내용 | 읽을 부분 |
|---|---|---|---|
| 01 | [HRDexDB](https://arxiv.org/abs/2604.14944) | 공통 물체에 대한 사람과 로봇의 파지 기록 | 프로젝트 Dataset Overview · 논문 초록 |
| 02 | [HACO](https://haco-release.github.io/) | 영상에서 손 표면의 어느 부분이 닿았는지 추정 | NeurIPS 논문 초록 · 프로젝트 소개 |
| 03 | [DexStitch](https://arxiv.org/abs/2610.17789) | 사람 영상을 로봇 시연으로 변환 | Fig. 2 접촉 기반 변환 · Fig. 3 기술 학습 |
| 04 | [Contact Transfer](https://arxiv.org/abs/2110.15532) | 접촉 면적과 모양을 손 사이에 전달 | Fig. 1 전체 과정 · 초록 |
| 05 | [CEDex](https://arxiv.org/abs/2509.24661) | 물체 형상에서 여러 로봇손의 파지 생성 | Fig. 2 파이프라인 · Fig. 3 손 부위 대응 |
| 06 | [C2Dex](https://arxiv.org/abs/2608.07045) | 시간에 따라 흔들리는 접촉을 물체 좌표계에서 요약 | Fig. 1 · Contact-Consistent HOI Reconstruction |
| 07 | [Boyd & Wegbreit](https://web.stanford.edu/~boyd/papers/fast_opt_force.html) | 주어진 접촉점에서 물체를 지지하는 힘 계산 | 초록 · 문제 정의와 점 접촉 모델 |
| 08 | [Hazard et al.](https://doi.org/10.1142/S0219843619500294) | 손의 기구를 분리해 접촉과 힘을 먼저 계획 | Fig. 1 · §3.1 Floating contact optimization |
| 09 | [TactoHand](https://arxiv.org/abs/2610.39585) | 사람 손 표면에서 힘을 예측하는 대안 | 초록 · 세 가지 표면 예측과 물리 제약 |
| 10 | [CARD](https://arxiv.org/abs/2610.36539) | 영상에서 힘 목표를 만들고 촉각으로 추종 | §3.1 · Appendix A 힘 추정 · Table 3 GRAB |
| 11 | [ReForce](https://arxiv.org/abs/2608.15560) | 시연의 힘 참조를 로봇 동작에 반영 | Fig. 2 · Fig. 3 · Table 1 측면 파지 |
| 12 | [CHORD](https://arxiv.org/abs/2607.00033) | 접촉이 물체에 만들 수 있는 힘과 토크로 학습 | Fig. 2 · §3.1 · Table 1 보상 항 비교 |
| 13 | [Yang et al.](https://arxiv.org/abs/2609.24093) | 시뮬레이션에서 사람 접촉을 복원하고 로봇에 전달 | Fig. 1 · §§3.2–3.4 · Table 3 |
| 14 | [SoftAct](https://arxiv.org/abs/2604.01224) | 가상 시연의 힘을 손가락에 분배 | 초록 · 2단계 힘 기반 리타게팅 |
| 15 | [Atar et al.](https://arxiv.org/abs/2606.15516) | 손마다 다른 힘 신호를 공통 물리량으로 보정 | 초록 · 물리 단위 보정과 로봇 간 전이 |

## 1. 사람 시연에서 접촉을 읽는 방법

### [01] HRDexDB　공통 물체에 대한 사람과 로봇의 파지 기록

**HRDexDB: A 4D Dexterous Grasping Dataset Across Human and Multiple Robot Embodiments**  
Lim et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2604.14944) · [원문 PDF](https://arxiv.org/pdf/2604.14944) · [프로젝트](https://snuvclab.github.io/HRDexDB/)  
먼저 볼 곳은 프로젝트 Dataset Overview · 논문 초록.

- **연구 내용**　여러 대의 동기화 카메라로 100종 물체에 대해 사람과 로봇을 포함한 다섯 형태의 손에서 약 3,200회 시도를 기록했다. 손과 물체의 3차원 궤적, 로봇 상태와 성패를 제공하며 접촉 지도 전이도 평가한다.
- **겹치는 지점**　같은 물체의 사람 시연과 로봇 파지를 연결할 수 있다. 데이터셋 전체, 현재 설치본, 이번에 처리한 표본의 분모를 구분해야 한다.
- **검증 과제**　같은 물체의 시연이 학습과 평가에 섞이는지 확인하고 물체 단위로 나눈다.

### [02] HACO　영상에서 손 표면의 어느 부분이 닿았는지 추정

**Learning Dense Hand Contact Estimation from Imbalanced Data**  
Jung & Lee · NeurIPS 2025 · [논문 정보](https://haco-release.github.io/) · [원문 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/ae484111f7a8f02aac14f25d5e7c498a-Paper-Conference.pdf)  
먼저 볼 곳은 NeurIPS 논문 초록 · 프로젝트 소개.

- **연구 내용**　접촉 정점이 적고 손끝에 몰리는 학습 데이터의 불균형을 다뤄, 영상에서 사람 손 표면의 접촉 영역을 조밀하게 추정한다.
- **겹치는 지점**　1단계에서 사람 손을 로봇손으로 맞추는 단서다. 3단계에서는 검출된 프레임 안에서 로봇 패드와 물체 사이의 기하 관계를 다시 계산한다. HACO 확률을 뉴턴 단위 힘으로 해석할 수 없다.
- **검증 과제**　HACO 선별과 전체 프레임 입력을 동일한 로봇 궤적에서 비교한다. 손가락별로 유효 접촉 후보가 한 번도 없는 비율을 기록한다.

### [03] DexStitch　사람 영상을 로봇 시연으로 변환

**DexStitch: Learning and Composing Dexterous Skills from Human Videos via Contact-Aware Robotic Inpainting**  
Choi et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2610.17789) · [원문 PDF](https://arxiv.org/pdf/2610.17789)  
먼저 볼 곳은 Fig. 2 접촉 기반 변환 · Fig. 3 기술 학습.

- **연구 내용**　손가락별 접촉을 이용해 로봇손 자세와 가림 순서를 맞추고 로봇 영상을 합성한다. 장시간 시연을 기술과 전환으로 분리해 정책 학습과 순차 실행에 사용한다.
- **겹치는 지점**　사람 영상의 접촉을 이용한 리타게팅과 합성은 강한 선례가 있다. 여기서 쓰는 것은 손가락별 궤적과 물체 표면의 대응이며, 합성 화질은 인양 성능의 증거가 아니다.
- **검증 과제**　시연에서 나온 후보와 물체 형상만으로 만든 후보를 동일한 후단 제어기에 넣어 시연의 추가 가치를 검증한다.

## 2. 다른 손 구조로 접촉을 옮기는 방법

### [04] Contact Transfer　접촉 면적과 모양을 손 사이에 전달

**Contact Transfer: A Direct, User-Driven Method for Human to Robot Transfer of Grasps and Manipulations**  
Lakshmipathy et al. · ICRA 2022 · [논문 정보](https://arxiv.org/abs/2110.15532) · [원문 PDF](https://arxiv.org/pdf/2110.15532) · [출판본](https://doi.org/10.1109/ICRA46639.2022.9811739)  
먼저 볼 곳은 Fig. 1 전체 과정 · 초록.

- **연구 내용**　사용자가 지정한 대응을 활용해 대상 손의 접촉 영역을 정하고, 이 영역을 만족하는 전체 손 자세를 최적화한다. 학습 없이 다른 손 구조에도 적용하는 방법을 제시한다.
- **겹치는 지점**　접촉 영역을 손가락에 할당해 관절 자세를 구하는 문제와 맞닿는다. 한 점으로 요약할 때 패드의 면적과 방향 정보가 손실될 수 있다.
- **검증 과제**　손끝 중심 오차 외에 실제 접촉 패치와 물체의 상대 위치, 패드의 법선 각도도 측정한다.

### [05] CEDex　물체 형상에서 여러 로봇손의 파지 생성

**CEDex: Cross-Embodiment Dexterous Grasp Generation at Scale from Human-like Contact Representations**  
Wu et al. · arXiv 2025 · [논문 정보](https://arxiv.org/abs/2509.24661) · [원문 PDF](https://arxiv.org/pdf/2509.24661)  
먼저 볼 곳은 Fig. 2 파이프라인 · Fig. 3 손 부위 대응.

- **연구 내용**　물체 점군에서 조건부 변분 오토인코더로 사람과 유사한 접촉 표현을 생성한다. 사람 손 부위를 로봇 구성에 맞게 합치고 부호 거리장으로 최적화한다. 4종 그리퍼의 대규모 파지 데이터를 보고했다.
- **겹치는 지점**　다른 손가락 수에 맞춰 접촉을 통합하는 발상에 선례가 있다. 이 연구는 특정 시연 없이 물체 형상만 받는 비교군의 근거가 된다.
- **검증 과제**　같은 물체·손·자세 탐색 예산 아래에서 시연 후보가 형상 전용 후보보다 실행 가능한 자세와 실제 인양을 얼마나 늘리는지 본다.

### [06] C2Dex　시간에 따라 흔들리는 접촉을 물체 좌표계에서 요약

**C2Dex: Contact-Consistent Reconstruction and Retargeting for Dexterous Manipulation from Monocular Video**  
Ren et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2608.07045) · [원문 PDF](https://arxiv.org/pdf/2608.07045)  
먼저 볼 곳은 Fig. 1 · Contact-Consistent HOI Reconstruction.

- **연구 내용**　단안 영상의 불안정한 프레임별 관측을 물체 기준 좌표계에서 모아 안정된 접촉을 복원한다. 이를 사람 궤적 복원과 로봇 리타게팅에 쓰고 잔차 강화학습으로 보정한다.
- **겹치는 지점**　시간적 요약과 접촉 보존을 독창성의 전부로 내세우기 어렵다. 현 구현은 손별 합성 궤적에서 로봇 패드 후보를 요약하고 이후 힘 전달을 평가한다.
- **검증 과제**　단일 프레임과 시연 단위 요약을 비교할 때 프레임 선택 규칙을 먼저 고정한다. 성공한 프레임만 골라 비교하지 않는다.

## 3. 손과 물체 사이의 힘을 정하는 방법

### [07] Boyd & Wegbreit　주어진 접촉점에서 물체를 지지하는 힘 계산

**Fast Computation of Optimal Contact Forces**  
Boyd & Wegbreit · IEEE Trans. Robotics 2007 · [논문 정보](https://web.stanford.edu/~boyd/papers/fast_opt_force.html) · [원문 PDF](https://web.stanford.edu/~boyd/papers/pdf/fast_opt_force.pdf)  
먼저 볼 곳은 초록 · 문제 정의와 점 접촉 모델.

- **연구 내용**　점 접촉과 마찰 원뿔을 가정하고 주어진 외력과 토크에 대해 평형을 이루는 작은 접촉력을 최적화한다. 이차 원뿔계획 등으로 풀 수 있는 고전적인 문제다.
- **겹치는 지점**　힘의 크기를 줄이는 목적 자체는 확립돼 있다. 현 탐색은 성공한 유한 후보 중 법선 명령 합이 작은 조합을 택한다. 전역 최소 힘이나 정적 해와의 동등성을 보장하지 않는다.
- **검증 과제**　같은 접촉점과 마찰계수에서 정적 평형 해를 구해 같은 추종기로 실행한다. 동적 접근과 인양을 포함한 탐색의 추가 비용을 함께 보고한다.

### [08] Hazard et al.　손의 기구를 분리해 접촉과 힘을 먼저 계획

**Automated Design of Robotic Hands for In-Hand Manipulation Tasks**  
Hazard et al. · Int. J. Humanoid Robotics 2020 · [논문 정보](https://doi.org/10.1142/S0219843619500294) · [원문 PDF](https://crl.ethz.ch/papers/IJHR2020-hands.pdf)  
먼저 볼 곳은 Fig. 1 · §3.1 Floating contact optimization.

- **연구 내용**　물체 목표 자세와 초기 접촉을 받아 손 기구를 배제한 상태에서 접촉 위치와 힘을 최적화한다. 그 계획을 만족할 기구를 합성하고 전체 손 동작을 다시 최적화한다.
- **겹치는 지점**　가상 접촉에서 시작해 손으로 옮기는 발상에 직접적인 선례가 있다. 우리는 손 기구를 고정하고, 이미 도달 가능한 후보의 동적 하중을 구한 뒤 첫 유효 접촉 위치에서 추종한다.
- **검증 과제**　전체 손에 같은 예산으로 직접 힘을 탐색하는 조건을 둔다. 가상 손끝이 탐색을 얼마나 줄이고 유효한 파지를 얼마나 놓치는지 함께 센다.

### [09] TactoHand　사람 손 표면에서 힘을 예측하는 대안

**TactoHand: Learning Geometry-Based Dense Hand-Surface Interaction Fields from Video**  
Xi et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2610.39585) · [원문 PDF](https://arxiv.org/pdf/2610.39585)  
먼저 볼 곳은 초록 · 세 가지 표면 예측과 물리 제약.

- **연구 내용**　단안 영상에서 접촉·근접도·3차원 힘을 손 표면에 걸쳐 예측한다. 물체 운동을 이용해 힘 학습을 제약한다.
- **겹치는 지점**　시연자의 힘을 직접 측정하지 않고도 힘을 얻는 선례다. 예측 대상은 사람 시연에서의 상호작용이다. 제안 실험은 대상 로봇의 접촉점에서 인양이 가능한 힘을 합성한다.
- **검증 과제**　사람 힘 복원 정확도는 현재 연구의 지표가 아니다. 이 모델은 문헌상 비교 대상이며 이번 힘 탐색에 TactoHand 추론을 사용했다고 쓰지 않는다.

## 4. 힘 목표를 전달하고 평가하는 방법

### [10] CARD　영상에서 힘 목표를 만들고 촉각으로 추종

**CARD: Contact-Anchored Retargeting for Dexterous Manipulation**  
Dai et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2610.36539) · [원문 PDF](https://arxiv.org/pdf/2610.36539) · [프로젝트](https://card-retargeting.github.io/)  
먼저 볼 곳은 §3.1 · Appendix A 힘 추정 · Table 3 GRAB.

- **연구 내용**　영상·모션캡처·촉각 장갑을 공통 접촉 표현으로 바꾼다. 영상에서는 Vid-HACO 접촉과 방향을 이용해 시연 구간의 합력·합토크를 균형화하고 손가락별 힘 목표를 만든다. 실물에서는 촉각 추종을 사용한다.
- **겹치는 지점**　무센서 영상에서 힘 목표를 합성하고 손끝에서 보정하는 선례다. 원 논문의 영상 방식은 별도 물체 모델 없이 작동한다. 우리 방식은 메시와 시뮬레이터를 더 요구하므로 그 비용을 정당화해야 한다.
- **검증 과제**　같은 로봇 접촉에서 정적 힘 균형을 사용한 조건과 동적 가상 인양 조건을 비교한다. 전자는 원 논문 재현과 구분해 자체 기준선으로 표기한다.

### [11] ReForce　시연의 힘 참조를 로봇 동작에 반영

**ReForce: Learning Force-aware Retargeting for Dexterous Manipulation**  
Wu et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2608.15560) · [원문 PDF](https://arxiv.org/pdf/2608.15560)  
먼저 볼 곳은 Fig. 2 · Fig. 3 · Table 1 측면 파지.

- **연구 내용**　사람 손끝 센서로 얻은 힘과 리타게팅된 동작을 받아 학습된 잔차 제어기가 관절 명령을 보정한다. 종이컵 측면 파지 재생에서 힘 오차를 직접 재생 0.309 N, ReForce 0.247 N으로 보고했다.
- **겹치는 지점**　힘 추종기를 쓰는 것 자체에 선례가 있다. 현 구현은 가상 손끝으로 참조를 만들고, 비례·적분 보정과 접촉 자코비안을 사용한다. 두 논문의 오차 정의와 장비가 달라 수치를 직접 비교할 수 없다.
- **검증 과제**　같은 힘 참조로 피드백을 끄거나 켠다. 힘 오차뿐 아니라 과도한 힘과 실제 인양 유지율을 함께 측정한다.

### [12] CHORD　접촉이 물체에 만들 수 있는 힘과 토크로 학습

**Learning Dexterous Manipulation Using Contact Wrench Guidance From Human Demonstration**  
Zhu et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2607.00033) · [원문 PDF](https://arxiv.org/pdf/2607.00033)  
먼저 볼 곳은 Fig. 2 · §3.1 · Table 1 보상 항 비교.

- **연구 내용**　사람과 로봇의 접촉이 물체에 유도할 수 있는 힘·토크의 공간을 비교하여 강화학습을 유도한다. 가까운 위치라도 법선이 다르면 기능이 달라질 수 있음을 다룬다.
- **겹치는 지점**　물체 중심의 힘과 토크를 이용하는 연구가 이미 있다. CHORD의 가능한 렌치 공간과 여기서 기록하는 한 번의 실제 힘 시계열은 의미가 다르다.
- **검증 과제**　첫 접촉 위치가 달라질 때 물체 중심에 대한 합토크 오차를 별도로 계산한다. 힘 오차가 작아도 회전 미끄러짐이 크면 렌치 보정 실험으로 전환한다.

## 5. 로봇손 구조와 구동기의 차이를 다루는 방법

### [13] Yang et al.　시뮬레이션에서 사람 접촉을 복원하고 로봇에 전달

**Dexterous Robot Manipulation from Human Demonstrations via Contact-Anchored Retargeting and Residual Policy Learning**  
Yang et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2609.24093) · [원문 PDF](https://arxiv.org/pdf/2609.24093)  
먼저 볼 곳은 Fig. 1 · §§3.2–3.4 · Table 3.

- **연구 내용**　모션캡처를 시뮬레이션의 MANO 손에서 물리적으로 보정해 접촉과 힘을 복원한다. 접촉 구조를 다른 손에 대응시키고 잔차 정책으로 실행을 안정화한다.
- **겹치는 지점**　물리 시뮬레이션으로 힘 정보를 얻고 여러 로봇손에 전이하는 경로가 존재한다. 우리는 로봇에 배정된 가상 손끝에서 과업에 맞는 힘을 탐색한다.
- **검증 과제**　새로운 손마다 재학습이 필요한지와 제어기 조정량을 공개한다. 입출력과 학습비가 다른 외부 성공률은 직접 비교하지 않는다.

### [14] SoftAct　가상 시연의 힘을 손가락에 분배

**Functional Force-Aware Retargeting from Virtual Human Demos to Soft Robot Policies**  
Yoo et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2604.01224) · [원문 PDF](https://arxiv.org/pdf/2604.01224)  
먼저 볼 곳은 초록 · 2단계 힘 기반 리타게팅.

- **연구 내용**　가상현실에서 접촉 패치와 힘이 포함된 사람 시연을 수집한다. 손가락별 힘을 배분하고 접촉 기하와 힘을 이용해 연성 로봇손의 목표 위치를 보정한다.
- **겹치는 지점**　가상 환경의 힘을 로봇 손가락에 배분하는 문제와 겹친다. 우리 입력에는 사람이 가한 힘이 없으며 손별 후보에서 다시 힘을 탐색한다.
- **검증 과제**　각 손가락에 같은 힘을 주는 조건과 손가락별 차이를 허용하는 조건을 비교한다. 하중 총량을 맞춰 분배 효과를 분리한다.

### [15] Atar et al.　손마다 다른 힘 신호를 공통 물리량으로 보정

**Transferring Contact, Not Just Motion: Compliant Grasping Across Dexterous Hands**  
Atar et al. · arXiv 2026 · [논문 정보](https://arxiv.org/abs/2606.15516) · [원문 PDF](https://arxiv.org/pdf/2606.15516)  
먼저 볼 곳은 초록 · 물리 단위 보정과 로봇 간 전이.

- **연구 내용**　시스템 식별로 각 손의 구동 신호를 관절 토크에 대응시키고 손끝 힘과 손가락별 하중으로 바꾼다. 이 신호를 정책 관측과 힘·위치 제어에 활용한다.
- **겹치는 지점**　같은 뉴턴 단위를 쓴다고 서로 다른 손에서 독립 힘 제어가 가능해지지는 않는다. 특히 평행 그리퍼는 양쪽 조가 하나의 구동 입력을 공유한다.
- **검증 과제**　로봇별로 달성 가능한 힘 오차와 포화율을 나눈다. 실물 단계에서는 손끝 센서 또는 구동기 보정으로 시뮬레이터의 관측을 대체해야 한다.

## 발표에서 지킬 구분

- [10]의 기본 리타게팅과 시뮬레이션 변형 CARD-physics를 구분한다. GRAB 50개에 대한 Table 3의 12%와 32%는 SPIDER와 CARD-physics의 과업별 엄격 성공률이다. 촉각 센서 유무만 바꾼 실험이 아니다.
- [11]의 Table 1은 동일한 녹화 참조를 사용한 실물 종이컵 파지 재생이다. 힘 오차와 물체 인양 성공은 다른 질문이다. 두 논문의 수치를 같은 축에서 순위로 매기지 않는다.
- [07]의 정적 힘 평형과 [12]의 접촉 렌치 공간은 서로 다르다. 전자는 특정 하중에 맞는 힘을 풀고, 후자는 접촉이 만들어 낼 수 있는 힘·토크의 범위를 비교한다.
- [10]의 Vid-HACO와 [02]의 HACO는 별개 모델이다. [09]의 영상 기반 사람 힘 예측, [13]의 시뮬레이션 복원, 제안하는 로봇별 힘 탐색도 구별한다.
- 논문별 ‘검증 과제’는 이번 연구를 위한 제안이다. 외부 방법의 이름은 원 구현을 동일 조건에서 평가한 경우에만 실험표에 쓴다.

선별 문헌 15편 · 2026년 12월 12일 확인. arXiv 표기는 인용한 공개 버전을 뜻한다. 학회 채택 여부를 추정하지 않았다. 요약은 논문, 저자 페이지와 공개 초록에 근거한다. 체계적 문헌고찰이나 우선권 조사의 범위는 아니다.
