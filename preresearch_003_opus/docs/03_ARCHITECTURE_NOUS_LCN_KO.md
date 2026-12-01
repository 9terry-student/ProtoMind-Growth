# PR003-03 — 신규 아키텍처: NOUS-LCN (Learner-Cell Network)

## 1. 한 문장
**지식은 학습하는 세포이고, 세포의 합성이 학습기이며, 세포들에 관한 지식 (위계 사전·템플릿·묶기) 이 다음 학습기를 만든다; 모든 증거는 계보를 가지며, 반례는 최소 완화로 진단되어 필요한 세포만 재검증된다.**

## 2. 구성요소

| 구성요소 | 수학 (02 문서) | 역할 |
|---|---|---|
| 인코더 세포 E_φ (JEPA) | §8 | 관측 → 잠재 z = (z^K 인증 섬유, z^free 자유 섬유). 선형 닫힌형 (행동 초과 분산 + 지식 조건 잠재) → 승인 시 신경 인코더 |
| 세포 C (형별: LTI 인수 세포, 선택 상태 세포, 선형 가우스 상태 세포, HMM/사건 세포, 결합자 세포, 신경 세포) | §1 정의 3 | 신념 q_C, 갱신 U_C, 맥락 위계 (μ_C, Ψ_C), 증거 원장 (계보), 긴장 e-과정, 탐침 정체성 |
| 합성 그래프 G (요인 그래프) | §1 명제 1, §4 | 기능 = 세포의 합성; 공유 세포 = 원리 (묶기); 공동 가능도 |
| 메시지 버스 | §7 | 국소 가능도 메시지 (기울기, 곡률, 정보 형식, 계보) — 이질적 갱신의 공통 인터페이스 |
| 증거 원장 | §5.1 | 계보 서로소 정보만 증거; 빌려온 신념 = 사전; 공분산 교차 (계보 미상) |
| 긴장 감시 | §5.2 | 세포·묶기·합성별 상시 유효 e-과정 (가우스 BF; 분포 무가정 대안) |
| 진단기 | §5.3 | 완화 R1–R6 중 최소 비용 완화 → 재검증 집합 |
| 성장 제어기 | §6 | 새 세포·분화·템플릿·컴파일·새 형 제안 → HOLD → 과제 간 전향 가치 e-과정 → 승격/롤백 |
| 스키마 | §2, §6 | φ 수준: 합성 구조의 사전 + 매개변수 위계 사전 + 템플릿 (학습기를 만드는 지식) |
| 탐구 | §3.2, §5.3 | 묶기 가설·완화 가설·가치 가설에 대한 기대 정보 이득으로 맥락·행동 선택 |

**계산 도구와 세계 지식의 구분**: 세포 **형** (갱신 알고리즘·결합자) 은 계산 도구 (HSP 또는 템플릿으로 생성된 것), 세포 **인스턴스와 신념·묶기·위계** 는 세계 지식 (CORE_GENERATED).

## 3. 생애 주기 의사코드

```
state: encoder E, cells {C}, graph G, schema S (structure prior + hierarchies + templates), ledger, monitors

for each life (context c):
  # 0. prior from knowledge: the learner for this life is formed from phi-level knowledge (prop. 2)
  for each template / hierarchy H in S:  prior_c(theta_C) <- p(theta | phi_H) mixed with the cell's context model (mu_C, Psi_C)
  predict structure before data: P(G' | S)   # zero-shot structure prediction (logged, scored later)

  for each batch / episode e (arrival order):
    z <- E(o)                                   # representation
    # 1. joint inference over the factor graph (cells learn when used)
    repeat until convergence (block coordinate, each cell its own algorithm):
       for each function g in G: compute local likelihood messages to its cells
       for each cell C: q_C <- U_C(prior_c, messages)       # Laplace / filter / closed form / gradient
    # 2. evidence + tension (own data only, lineage-disjoint)
    for each cell C used: ledger.add(C, lineage=e, info, estimate); fire = monitor[C].update(local estimate vs reference)
    for each tie / composition edge: same with its own statistic
    # 3. falsification diagnosis (only when a monitor fires or a prediction fails)
    if fire:
       R* = argmin_{R in R1..R6} [ dDL(R) - dloglik(R) ]   computed from stored information-form statistics
       re-verify only support(R*): HOLD the revised cells / edges; others keep certification
    # 4. free fiber: new structure
    residual <- z^free prediction residual; propose new cells (free-fiber learners) -> HOLD if prequential gain > DL
    # 5. encoder update: requests from cells (knowledge -> representation)
    E <- update(E, sum_C grad l_C(z)) + free-fiber JEPA energy + innovation regulariser     [closed form or gradient G-PR3-1]

  # end of life ("sleep"): growth on the phi level
  for each HOLD item: promote if its across-task value e-process crossed 1/alpha, roll back if refuted
  contexts: update (mu_C, Psi_C) for every cell; split cells with Psi_C > 0 and clustered contexts (differentiation)
  templates: fit hyperpriors over cells of the same type/role (abstraction of learning rules) -> new template learners
  compile frequently co-used composites with strong posterior correlation into single cells (whitened coordinates)
  identity: for ties observed in >= 2 contexts, run the covariation test; untie if refuted (principle falsified)
  inquiry plan for next life: contexts / actions maximising information about open ties, HOLD items, competing relaxations
  learning-ability audit: held-out task family learning curves (not knowledge counts)
```

## 4. 지식에서 학습기로 — 다섯 경로 (지시서 §5 의 각 방향과 수학)

| 방향 | NOUS-LCN 의 구현 | 수학 |
|---|---|---|
| 반복 구조의 학습 단위화 | 자주 함께 쓰이는 합성의 컴파일 (백색화 좌표의 단일 세포) | 02 §6 |
| 개념세포 간 합성 | 합성 그래프 = 학습기 (메시지 전달) | 명제 1 |
| 학습 기저·추정기의 생성 | 위계 사전 / 템플릿 (φ 수준) 이 다음 과제의 사전과 유효 차원을 정함 | 명제 2, 3 |
| 공통 학습 규칙의 추상화 | 같은 형·역할의 세포들에 대한 초사전 → 템플릿 학습기 | §6 |
| 새로운 상태 갱신 규칙 | 상태 세포의 템플릿 (동역학 족의 위계) + 새 형 등록 (결합자 + 자유 예측기) | §6 |
| 분화·전문화 | 맥락 위계 Ψ_C > 0 → 자식 세포 (부모 사전) | §3.1, §6 |
| 여러 학습기의 조합으로 새 표현 | 세포 에너지의 요청이 인코더를 바꿈 (지식 → 표현), 자유 섬유가 새 세포를 낳음 (표현 → 지식) | §8, 명제 11 |

**외부 연구자의 알고리즘 추가 vs Core 의 계산 구조 발전**: 세포 형 목록·결합자·갱신 알고리즘의 집합은 HSP (외부) 다. Core 가 형성하는 것은 세포 인스턴스·묶기·위계·템플릿·컴파일된 합성·새 형 (기존 결합자의 합성) 이다. 새 갱신 알고리즘 자체의 발명 (예: 새로운 최적화 규칙) 은 이 설계의 범위 밖이며 정직하게 남는 한계다.

## 5. 탐구와 지식 신뢰의 결합
탐구는 독립 정책 부품이 아니라 **열린 가설의 정보 이득** 이다: (i) 묶기 (같은 원인?) — 원인을 바꾸는 맥락 (명제 5′), (ii) 완화 경쟁 (R2 vs R3 등) — 서로 다른 식별 신호를 내는 자료, (iii) HOLD 항목의 가치 — 그 구조가 다르게 예측하는 과제. 충분한 증거 (e-과정 문턱 또는 사후 승산) 에서 멈춘다.

## 6. Federated / 모듈 학습
- 같은 세포를 여러 생애·학습기가 학습: 계보 서로소 정보 형식의 합 (정확한 분산 베이즈).
- 다른 학습기에서 온 지식: 사전 (증거 아님) + 긴장 감시 → 전이 오염의 확산 차단 (P2).
- 다른 잠재 좌표: 탐침 앵커 정렬 사상 T 로 통계량 변환; 앵커 공 (Neon 정리 1R) 으로 정체성 유지.
- 매개변수 평균은 쓰지 않는다 (서로 다른 좌표·다른 계보에서 평균은 정의되지 않거나 이중 계수).
