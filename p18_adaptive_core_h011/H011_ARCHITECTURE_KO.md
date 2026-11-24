# P18 H011 아키텍처 설계서: Adaptive Concept Core (`H011_ARCHITECTURE_KO.md`)

- **연구 ID:** `H-P18-H011-ADAPTIVE-CONCEPT-CORE`
- **설계 원칙:** H010 방향 B(근본적 학습 구조 재설계)의 **반증 가능한 최소 연속 표현 Core**
- **과학적 상태:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD` / `NOT_INDEPENDENTLY_VERIFIED`

---

## 1. H001–H010에서 제거한 7가지 가정과 H011의 구조적 해법

| 폐기된 기존 가정 (H001–H010) | H011 Adaptive Concept Core의 대안 |
|---|---|
| 1. 고정 소형 RFF 기저 | **학습 가능한 연속 개념 슬롯(`ConceptSlot`)**: 경사하강법(AdamW)으로 입력 $(x, a)$에서 직접 연속 잠재 표현 $z_k \in \mathbb{R}^2$을 형성 |
| 2. 수동 다항 합성 기저(`[z, z^2, z0*z1]`) | **미분 가능 합성 읽기 헤드(`CompositionalHead`)**: 희소 게이트된 슬롯 출력 $\tilde{\mathbf{z}} = \mathbf{g} \odot \mathbf{z}$와 소형 비선형 MLP/이중선형 조합을 경험으로 학습 |
| 3. 고정 페널티(`1+0.08k`) + 마진(`0.96`) | **OOS 검증 기반 슬롯 생성·재사용·병합·철회**: 기존 동결 슬롯 재사용으로 미설명 잔차가 남을 때만 새 슬롯을 생성하며, L1 희소 게이트로 무관 슬롯을 억제 |
| 4. 자기 오차 비례(`2.5*sigma^2`) 변화 탐지 | **절대+보정 잔차 놀람(Calibrated Residual Surprise) 탐지**: 절대 하한 + OOS 검증 잔차 분포(90백분위+IQR) 기반 탐지로 초기 과소적합에 의한 탐지 마비 방지 |
| 5. 입력 유클리드 거리 단독 보류(`should_hold`) | **이분산(Aleatoric) + 3-멤버 앙상블(Epistemic) 이중 불확실성**: 가우시안 NLL 예측 분산 $\hat{\sigma}_{\text{ale}}^2$로 비식별 잠재 교란을 분리하고, 앙상블 분산 $\hat{\sigma}_{\text{epi}}^2$로 추가 개입으로 줄일 수 있는 지식 부족을 구별 |
| 6. 사전 지정 `.0/.1` 독립 출력 채널 | **공유 슬롯 풀 + 경험 기반 기능 의존성 추정**: 출력별 독립 채널을 미리 하드코딩하지 않고, 슬롯 출력 섭동 민감도 $\partial \hat{y}_j / \partial z_k$로 실제 계산 의존성을 경험적으로 측정해 선택적 개정 |
| 7. 노드 생성·채택 = 개념 발견 | **발견 전/후 인과 개입 + 동등 용량 일반 신경망 대조**: 관련/무관 차단, 임의/이질 치환, 복구, 동일 예산 재적응 및 `ADAPTIVE_DENSE`·`MODULAR_NEURAL`·`REPLAY_NEURAL` 대비 기능적 이득으로만 판정 |

---

## 2. 핵심 모듈 구조 (`core.py`)

### 2.1 `ConceptSlot` (독립 입력·동결 가능 모듈)
- 각 개념 슬롯 $k$는 독립된 소형 신경 인코더 $e_k: \mathbb{R}^{d + |\mathcal{A}|} \to \mathbb{R}^{m}$ (`Linear(7, h) -> SiLU -> Linear(h, m) -> Tanh`, 기본 `h=16, m=2`)를 갖는다.
- **중요 설계 결정 (Section 6.3 대응):** 모든 슬롯이 하나의 가변 공유 trunk에 얽혀 있으면 trunk 갱신 시 동결 슬롯의 기능까지 붕괴한다. 따라서 각 `ConceptSlot`은 원시 공개 입력 $(x, a)$ (또는 명시적으로 동결된 상위 슬롯 출력)에서 독립적으로 계산되므로, **다른 슬롯을 수정해도 동결 슬롯의 실제 출력 함수가 0-드리프트로 보존**된다.

### 2.2 `SparseGatedReadout` & `SlotGrowthController`
- 각 단계/기능 $j$는 현재 슬롯 은행 $\{e_1, \dots, e_S\}$에 대해 학습 가능한 희소 게이트 벡터 $g_j = \sigma(\alpha_j) \in (0, 1)^S$ (L1 희소화 적용)를 통해 활성 슬롯을 선택하고, 게이트된 슬롯 벡터 $\mathbf{z}_j = [g_{j,1} e_1(x,a), \dots, g_{j,S} e_S(x,a)]$와 잔차 직결 경로로부터 비선형 헤드 $h_j(\mathbf{z}_j, x, a)$를 예측한다.
- **경험 기반 성장 (`GROWTH_FULL`):**
  1. 먼저 기존 동결 슬롯들의 희소 재사용만으로 OOS 검증 오차를 평가한다.
  2. 기존 슬롯 재사용으로 OOS 검증 오차가 충분히 낮아지지 않으면(미설명 잔차 초과), **신규 `ConceptSlot`을 생성**하여 잔차 표현을 학습하고 OOS 검증에서 유의 개선 시 슬롯 은행에 등록한다.
  3. 기존 슬롯과 코사인 유사도 $> 0.92$인 중복 슬롯은 병합/철회 후보로 기록한다(`MODULE_GROWTH_TRACE.jsonl`).
- **명시적 비교 분리:** Phase 2에서는 `DENSE_BASELINE`, `FIXED_MODULES`, `ADAPTIVE_ROUTING`(고정 슬롯+희소 라우팅만), `GROWTH_FULL`(생성+분리+재사용), `GROWTH_BLOCK`, `RANDOM_GROWTH`, `CAPACITY_MATCH`를 분리해 **성장 효과 vs 희소 라우팅 효과 vs 용량 증가**를 해부한다.

### 2.3 경험 기반 의존성 추정 및 버전 선택적 개정 (`Phase 3`)
- **기능 의존성 행렬 $D_{j,k}$:** 각 출력/기능 $j$와 슬롯 $k$에 대해, 검증 입력에서 슬롯 $k$의 출력을 평균값으로 치환(ablation)했을 때 출력 $j$의 제곱 변화량 $\mathbb{E}[(\hat{y}_j - \hat{y}_j^{(-k)})^2]$으로 실제 계산 의존성을 추정한다(평가자 참 의존성 미사용!).
- **변화 탐지 및 귀인:** 보정된 OOS 잔차 분포(중앙값+IQR 기반 상한과 절대 하한 결합)를 초과한 출력 집합 $B$를 식별하되, 일시적 이상치(예: 20% 오염)에 과민 반응하지 않도록 **절사/중앙값 잔차(trimmed/median residual)** 를 사용한다.
- **선택적 개정 및 버전 보관:** 깨진 출력 $B$에 강하게 연결되고 보존된 출력 $P$에는 약하게 연결된 슬롯만 개정(또는 새 슬롯 분기)하고, 교체 전 슬롯과 헤드의 실행 가능 상태·예측 잠금·반증 관측을 `version_archive`에 보관한다. 과거 법칙이 재성립(`P3_LAW_RETURN`)하면 보관 버전을 실측 비교해 복구할 수 있다.

### 2.4 이중 불확실성 모니터 (`Phase 4`)
- 각 예측 헤드는 평균 $\hat{\mu}(x, a)$와 로그 분산 $\log \hat{\sigma}_{\text{ale}}^2(x, a)$를 동시 출력하는 **이분산(Heteroscedastic) NLL 헤드**로 학습하며, 서로 다른 부트스트랩/초기화 시드의 **3-멤버 앙상블**로 인식적 불확실성 $\hat{\sigma}_{\text{epi}}^2(x, a) = \mathrm{Var}_m[\hat{\mu}_m(x, a)]$을 계산한다.
- **우연적/비식별 보류(`HOLD`):** 총 불확실성이 아니라 **예측 우연적 분산 $\hat{\sigma}_{\text{ale}}^2$** (또는 OOS 보정 임계치 초과)가 비식별 교란 영역을 구분하며, **인식적 불일치 $\hat{\sigma}_{\text{epi}}^2$** 는 추가 개입 질의 선택을 유도해 실제로 줄어들 수 있는 불확실성을 축소한다.

### 2.5 예측-전이 공유 표현 및 폐루프 계획 (`Phase 5`)
- Outcome 예측기와 State Transition 예측기가 (1) 완전히 독립된 표현(`INDEPENDENT_PRED_TRANS`), (2) 전체 슬롯 공유(`SHARED_PRED_TRANS`), (3) L1 희소 게이트로 일부 슬롯만 선택 공유(`PARTIAL_MODULE_SHARE`), (4) 공유 경로 차단(`SHARED_PATH_BLOCKED`), (5) 동일 용량 고정 기준선(`FIXED_CAP_BASELINE`)을 비교하며, 실제 평가자 전이 후 새 관측에 따라 매 스텝 재계획하는 3-스텝 폐루프 제어를 수행한다.
