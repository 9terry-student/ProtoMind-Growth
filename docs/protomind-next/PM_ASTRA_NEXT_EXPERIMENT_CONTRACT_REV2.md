# PM-ASTRA-NEXT 최소 개발 실험 계약 (Rev 2 — 단일 동결판)

- **문서 ID**: `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md`
- **선행 원본**: `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT.md` (무변경 보존) · 감사 기준: `PM_ASTRA_NEXT_INDEPENDENT_AUDIT_20261127_KO.md` (`4703e20c`)
- **설계 출처**: `EXTERNAL_RESEARCH_AGENT (Codex Neon)`
- **상태**: `FROZEN_DEV_CONTRACT_REV2` / `DEV NOT_EXECUTED` / `CONFIRMATION NOT_EXECUTED`
- **적용 헌장**: ProtoMind Constitution P01–P18 (`RESEARCH_CONSTITUTION.md`, SHA-256 `4e9029e3130c88f6`)

> **단일 동결 원칙**: 본 문서에는 "A 또는 B" 형태의 대안 예산·모호한 판정 기준이 존재하지 않는다. 표와 본문의 모든 통과·반증 기준이 1:1로 일치한다.

---

## 1. 7대 검증 계약 (단일 확정 정의)

| 계약 ID | 단계 | 핵심 측정량 및 확정 통과 기준 (표 = 본문 완전 일치) |
|---|---|---|
| **C1** (단일 궤적 행동 관계 학습) | **Phase 1 필수** | 인간 지정 `Pair` 손실 **0** 상태에서, **W1·W2**의 `N1_Blocked`와 `N1_Exact` 모두 held-out 행동 효과 MSE가 `Zero-Contrast` 대비 **$\le 50\%$ 이하**이며, **W1·W2·W4**에서 동일 경험 `B006_Delta_NLL`을 엄격히 상회. (`Batch_Ridge_Ref` 비율은 진단 지표로 별도 보고; 통과 게이트에 혼입 금지.) |
| **C2** (지식 보존과 선택적 수정) | Phase 2 | 비세대 연속 생애에서 반례 영역 수정 후 $\Sigma$-공액(블록 대각) 직교 영역 MSE 열화 $\le 10\%$, 전역 망각 대조군 우위. |
| **C3** (부호-불변 활용 및 안전 비전이) | **Phase 1 필수** | • **Aligned($+b$)**과 **Opposite($-b$)** **양쪽 모두**에서 `N1_Exact` AUC < `N1_Blocked` AUC (W1·W2 각각 최소 6/8 roots, paired 부트스트랩 95% CI 상한 $< 0$).<br>• **W_IND·W_TABLE**: `N1_Exact` AUC $-$ `N1_Blocked` AUC $\le +0.005$ (실질 비열화).<br>• **W_NULL**: $T=24$에서 `N1_Exact` 행동 MSE $\le 0.030$ (Null 분산 `0.333`의 $9\%$ 이하) **AND** $T=8 \to 16 \to 24$에서 MSE 단조 감소·$\pi(\mathcal{M}_0)$ 단조 증가 *(유한 표본 탐색 세금 인정, 점근 거동 검증)*. |
| **C4** (부모 삭제 형성 촉진 $V_{\text{form}}$ & 게이지/충실도 분리) | **Phase 1 필수** | • **C4a (게이지 동치 게이트)**: `Equiv-Gauge-Parent` ($-c\mathcal{O}_{\text{rel}}$)는 `Related`와 정확 동치($|\Delta\text{AUC}| < 10^{-5}$ FP32).<br>• **C4b (Parent-OFF 내용 특이성, $g_{\text{read}}=0$)**: 봉인된 자녀 단독 평가에서 `Related`가 **`Blocked`, `Structurally-Wrong-Parent`, `Unrelated-Parent`, `Sham-Parent`**를 W1·W2 모두에서 상회, 그리고 **W1·W2 균형 Aligned+Opposite에서 `Copy_Init` 상회** *(W4 근사-항등 환경에서는 Opposite 및 Minimax 최악 위험 기준 적용)*.<br>• **C4c (컴파일 충실도 분리 감사)**: 가상 잔차 MSE, held-out 교사-대-컴파일 불일치 MSE, $\Psi_{\text{virt}}$ 유효 랭크를 $V_{\text{form}}$과 별도로 완결 보고. |
| **C5** (3세대 조부모 삭제 재귀 매개) | **Phase 1 필수** | 조부모 $\mathcal{O}_1$ 완전 삭제 후, 봉인된 $\mathcal{O}_2^{\text{sealed}}$만 전달받은 3세대에서 `K3[K2_from_N1]`가 **`K3[Blocked]`, `K3[K2_from_Blocked]`, `K3[ChildSwap]`, `K3[Unexperienced_Copy_K1]`**를 모두 상회 (W1 최소 7/8 roots, W2 최소 6/8 roots 및 paired 평균 우위). |
| **C6a** (독립 규칙 전이 — 주 계약) | **Phase 1 필수** | Donor에서 학습·동결한 느린 규칙 $\theta$만 Recipient 신규 가족(`W1→W2`, `W2→W1`)으로 이전(**모든 빠른 상태 $\mathcal{S}=0, \mathcal{K}_0=\varnothing$**). `Scratch`, `Fixed_Delta_Linear`, `MAML_Inner3` 대비 초기 학습곡선 AUC 비교 보고. *(탐색적 `C6b: θ+K 전이`는 별도 표로 분리)* |
| **C7** (능동 탐구 확장) | Phase 2 | $\epsilon_{\text{exp}}=0.20$ 혼합 D-최적 능동 행동 선택이 동일 환경 상호작용 예산의 무작위 탐색 대비 법칙 식별 MSE 단축. |

---

## 2. 단일 확정 환경 명세 (전 환경 순수 스칼라 I/O: $o_t \in \mathbb{R}, a_t \in [-1, 1]$)

모든 환경 식·숨은 상태·계수는 `EVALUATOR_ONLY`이며 학습 API에 절대 노출되지 않는다. 모든 양성 가족의 지원 행동은 외생 균등 무작위 $a_t \sim \mathrm{Uniform}[-0.85, 0.85]$ (W4는 B-006 호환 $[-0.65, 0.65]$)로 **외생성 및 양성 조건(Positivity)**을 만족한다. 질의 행동은 절반 in-support, 절반 OOD $|a| \in [0.70, 0.95]$ (W1/W2는 $[0.85, 1.00]$)로 구성한다.

### 2.1 Phase 1 주 양성 가족 및 역할별 환경 매트릭스

| 환경 ID | 역할 | 정확한 동역학 (`EVALUATOR_ONLY`) | 계수 분포 및 식별 조건 |
|---|---|---|---|
| **W1** (Compositional Wave-Drive) | **주 양성 (C1·C3·C4·C5)** | $q' = 0.55 q + 0.35 h_g(a) + \epsilon$, $o' = q' + \xi$ ($\sigma=0.015$).<br>$h_1(a)=s\sin(\omega a)$, $h_2(a)=b[0.8\tanh(2h_1)+0.5h_1^2]$, $h_3(a)=c[0.9h_2+0.6h_2^2]$. | $s\in\{\pm 1\}$, $\omega\sim U[3.2, 4.4]$, $b,c\sim \{\pm 1\}\times U[0.75, 1.35]$ 독립 추출. `Structurally-Wrong`은 $\omega' = \omega + 2.8$ ($\cos^2 < 0.25$). |
| **W2** (PO Mode-Switch) | **주 양성 (C1·C3·C4·C5)** | 숨은 $z\in\{\pm 1\}$, $p_{\text{flip}}=\sigma(1.8a+0.6q)$, $q'=\tanh(0.55q+0.45 z' f_g(a)+0.15z)+\epsilon$, $o'=q'+\xi$ ($\sigma=0.015$).<br>$f_1(a)=s\tanh(\omega_2 a + 0.5 s a^2)$, $f_2(a)=b[0.7f_1^2+0.6f_1]$, $f_3(a)=c[0.8f_2+0.5\tanh(2f_2)]$. | $\omega_2 \sim U[1.8, 3.0]$ (`Structurally-Wrong`은 $\sin(6.0 a)$ 비동치 형상). $z$ 부호 비식별성 제거를 위해 평가 시 4-스텝 실제 이력 prefix 후 동일 $(q,z,u_{\text{flip}})$ 포크로 $\Delta(h)$ 측정. |
| **W3_SHARED_ROT** (6-Tap Scalar FIR Symmetry) | **N1 vs N2 원리 분리 (2세대)** | 순수 스칼라 6-tap FIR: $o_{t+1} = 0.4 o_t + \sum_{k=0}^5 w_{g,k} a_{t-k} + \xi_t$ ($\sigma=0.02$).<br>$w_1 \sim \mathcal{S}^5$, $w_2 = b\,(R_{\text{family}} w_1)$. | **$R_{\text{family}} \in SO(6)$는 가족 내 고정 공유 반대칭 직교행렬**($R^\top=-R \implies w_1^\top R w_1 \equiv 0$, 2×2 블록 90° 회전). **N2 $\gg$ N1 분리 검증용** ($T_{\text{sup},2}=8$ 소표본). |
| **W3_IND_ROT** (Unidentifiable Rotation Control) | **W3 식별성 음성 대조** | W3와 동일하나 **계보마다 독립 무작위 Haar $R_{\text{lineage}} \sim SO(6)$** 추출. | $I(w_2; w_1) = 0$. N2 포함 어떤 학습기도 `Blocked`를 유의하게 상회할 수 없음을 확인. |
| **W4** (Legacy B-006 Drive/Switch) | **역호환 비교 (C1·C3 보조)** | B-006과 동일한 Drive/Switch(Aligned, Opposite, Independent) 동역학. | **Pair 손실 0** 단일 궤적에서 B-005/B-006 대비 개선 및 Opposite 붕괴 해소 비교. (주 C4/C5 공동 합격 게이트와 별도 섹션으로 보고.) |

### 2.2 필수 음성 및 비전이 대조 세계

| 대조 세계 ID | 정확한 정의 | 검증 목표 |
|---|---|---|
| **W_OPP** | W1·W2 평가 계보 중 $b < 0$ (반대 부호) 정확히 50% 층화 배정 | C3 Opposite 긍정 전이 (`N1 < Blocked`, `Copy` 붕괴 대조). |
| **W_IND** | 세대 1과 세대 2의 주파수·함수형을 완전 독립 추출 (예: G1 $\sin(\omega_1 a)$, G2 $\cos(\omega_2 a + \phi)$ with $|\omega_2-\omega_1|\ge 2.5$) | C3 안전 비전이 (`N1 - Blocked <= +0.005`). |
| **W_TABLE** | 유한 상태 $s \in \{0,\dots,6\}$, 행동 $a \in [-1,1]$ 5등분 양자화(폭 `0.4`), 스칼라 관측 $o_t = (s_t-3)/3 + \xi_t$ ($\sigma=0.01$). 세대마다 독립 무작위 $7\times 5$ 전이표 재추첨 ($T_{\text{sup}}=24, T_{\text{qry}}=24$). | 내용 무관 세대 간 통계 선험만 존재할 때 거짓 내용 전이 부재 확인. |
| **W_NULL** | $o' \sim \mathrm{Uniform}[-1, 1]$ (분산 $1/3$, 행동·과거·부모와 완전 독립). | C3 Null 오적합 상한($\le 0.030$) 및 $T=8\to 16\to 24$ 단조 수렴 검증. |

---

## 3. 단일 동결 예산, 대조군 및 인과 개입 매트릭스

### 3.1 단일 확정 시드 및 예산 (대안 없음)
- **CPU Mechanism Gate**: FP64, `exp08` 규약의 **G1–G8 전원 통과 필수**.
- **CPU Smoke**: `SMOKE_ROOTS = [270001, 270002]` (2 roots), W1/W2, `4 windows × batch 2`, 전 메니페스트 SHA-256 및 원시 지표 재계산 일치 (**과학 결론 금지**).
- **Phase 1 DEV (단일 고정 예산)**:
  - **독립 시드**: `DEV_ROOTS = [271001, 271002, 271003, 271004, 271005, 271006, 271007, 271008]` (**8개 독립 root**).
  - **훈련 예산 (전 Arm 동일)**: `N_WINDOWS = 80`, `BATCH_LINEAGES = 4`, `N_GENS = 3` (W3는 2세대 × 120 windows로 총 전이 일치), `T_SUP = 24`, `T_QRY = 24` $\implies$ 계보당 `144` 전이, **Job당 정확히 `46,080` training transitions** (W1/W2/W4 동일).
  - **평가**: Milestone `0 / 20 / 40 / 80`, root당 미관측 16개 법칙(Aligned 8 + Opposite 8 층화) × 세대별 32개 평가자 포크 쌍, 지원 곡선 시점 $t \in \{4, 8, 12, 16, 24\}$ 정규화 사다리꼴 AUC.
  - **비용 원장**: 모든 Arm에 대해 고유 환경 전이 수, 반복 재생 수, 활성 파라미터 수($\le 3,600$), 동적 상태 bytes, 추정 MAC, 실측 CPU/GPU wall time, peak RAM/VRAM을 동일 원장에 기록한다.
- **독립 확증 (Confirmation)**: Phase 1 DEV 완료 및 코드·하이퍼파라미터·환경 해시 동결 이후, 별도 승인 하에 **미공개 신규 시드 `CONFIRM_ROOTS` ($\ge 24$개 독립 root)**에서 단 1회 실행한다. DEV 시드 재사용 및 사후 임계값 변경을 엄격히 금지한다.

### 3.2 대조군 및 노출/계산 분리 규약
- **주 비교군**: `N1_Exact`, `N1_Cut`, `N1_Blocked`, `N1_Compositional` ($g_{\text{read}}=1$), `N2_Exact`, `N2_Blocked`.
- **외부 기준선 (전원 단일 궤적 NLL-only, Pair 손실 0)**:
  - `B006_Delta_NLL` (기존 PM-ASTRA Delta, 3,507 params)
  - `Copy_Init` (이전 세대 빠른 가중치 직접 승계, $W_0 = W_{\text{parent}}$)
  - `Raw_Replay_MatchedExposure` (**추가 환경 전이 0**, 현재 세대 지원 24전이를 동일 계산 예산 내 3회 재학습 — 순수 최적화/재생 효과 분리)
  - `Raw_Replay_UpperBound` (이전 세대 원시 24전이 추가 접근 허용 — **노출 비일치 참고 상한**, 주 공정 비교와 별도 표기!)
  - `Std_GRU_Adam`, `MAML_Inner3`, `Fixed_Delta_Linear`
  - 참고선(비공정 특권 기준): `B006_Delta_Pair` (`HUMAN_SPECIFIED_PRIOR` Pair 손실 명시), `Batch_Ridge_Ref` (`EVALUATOR_ONLY` 참고선).
- **동결 체크포인트 P17 개입 배터리**:
  - **G2**: `Related`, `Blocked`, `Equiv-Gauge (-2.5*P)`, `Structurally-Wrong`, `Natural-Opposite-World`, `Unrelated`, `Sham (노름/RMS 일치 직교 회전)`, `Restore` (FP32 오차 `< 1e-5`).
  - **G3 (조부모 완전 삭제)**: `K3[K2_from_N1]`, `K3[Blocked]`, `K3[K2_from_Blocked]`, `K3[ChildSwap]`, `K3[Unexperienced_Copy_K1]`.
- **필수 식별성·충실도 진단**: 전 root의 슈어 보수 $\lambda_{\min}(G_{aa\mid s})$ 및 $\kappa(G_{aa\mid s})$, 컴파일 가상 MSE vs held-out 교사-대-컴파일 불일치 MSE, $\Psi_{\text{virt}}$ 유효 랭크, NIG 사후 $\pi_m$ 궤적.

---

## 4. 공동 판정 및 즉시 반증 규칙 (Zero Ambiguity)

- **`SUPPORTED_DEV` (공동 개발 지지)**: W1 및 W2에서 **C1, C3, C4a, C4b, C5**의 확정 기준을 모두 충족하고, P17 원장 완결률 100% 및 `Restore` 오차 $< 10^{-5}$(FP32)를 달성한 경우. (W3의 N2 vs N1 분리, W4 역호환, C6a 규칙 전이는 별도 하위 판정으로 동시 기록.)
- **`FALSIFIED_DEV` (즉시 기각)**:
  1. W1 또는 W2의 Opposite($b<0$)에서 `N1_Exact`가 `N1_Blocked`보다 악화, **OR**
  2. `G2B / C4a` 사영 게이지 동치 위반($|\Delta\text{AUC}| > 10^{-4}$), **OR**
  3. `C4b`에서 `Related`가 `Structurally-Wrong` / `Unrelated` / `Sham` 중 하나라도 상회하지 못함, **OR**
  4. 부모 삭제($g_{\text{read}}=0$) 봉인 번들에서 형성 이득이 소멸, **OR**
  5. `C5` 3세대 조부모 삭제 매개에서 `K3[K2_from_N1]`가 `K3[K2_from_Blocked]` 또는 `K3[ChildSwap]`을 상회하지 못함.
- **다중성 보정**: 독립 확증 단계에서는 1차 대비 목록(C1-W1, C1-W2, C3-Aligned, C3-Opposite, C3-Null, C4b-Wrong, C4b-Sham, C5-W1, C5-W2)을 사전 동결하고 **Holm-Bonferroni** 또는 **root-cluster max-statistic**으로 보정한다.
- **8대 정보 유입 경로 감사(P18)**: `data`, `prompts`, `teacher_signals`, `rewards`, `model_initialization`, `memory`, `training_loss`, `evaluation_path` 전 경로에 대해 자동 누출 검사 및 SHA-256 원장을 유지한다.
