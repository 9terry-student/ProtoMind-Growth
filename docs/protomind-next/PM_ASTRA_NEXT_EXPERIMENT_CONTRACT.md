# PM-ASTRA-NEXT 최소 개발 실험 계약 (Minimal Development Experiment Contract)

- **문서 ID**: `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT.md`
- **연구 계보**: `PM-ASTRA` (`research/protomind-next`)
- **설계 출처**: `EXTERNAL_RESEARCH_AGENT (Codex Neon)`
- **기준 HEAD**: `eef2c55a8c11110cfa8f55550d908e91d746896c` (2026-11-27 KST)
- **현재 상태**: `CONTRACT_PROPOSED` / `DEV NOT_EXECUTED` / `CONFIRMATION NOT_EXECUTED`
- **적용 헌장**: ProtoMind Constitution P01–P18 (`RESEARCH_CONSTITUTION.md`, SHA-256 `4e9029e3130c88f6`)

---

## 1. 핵심 연구 가설과 7대 검증 계약 분리

본 계약은 단일 점수 향상이 아니라, **지식이 새로운 학습 연산자를 형성하고 그 효과가 부모 없이 손자 세대까지 전이되는지**를 반증 가능하게 판별하기 위해 7개 능력을 엄격히 분리된 검증 계약으로 정의한다.

| 계약 ID | 검증 대상 능력 | 핵심 측정량 및 결정적 비교 | 통과가 주장할 수 있는 범위 (과장 금지) |
|---|---|---|---|
| **C1** | **실제 행동 관계의 단일 궤적 학습** | 인간 지정 `Pair` 손실 **0** 상태에서, 단일 사실 궤적 학습 후 held-out 행동 효과 MSE가 `Zero-Contrast` 및 `PM-ASTRA B-005 NLL-only`보다 엄격히 우수하며 `Batch Ridge`의 $2\times$ 이내 | 단일 궤적 인과 효과 식별 (자율 목적 발견 아님) |
| **C2** | **기존 지식의 보존 및 비간섭** | 연속 생애(Phase 2)에서 반례 발생 영역(Domain A) 수정 시 직교 영역(Domain B) MSE 열화 $\le 10\%$ (전역 망각 대조군 대비 우월) | 선택적 보존과 수정의 균형 (P10) |
| **C3** | **기존 지식의 안전한 활용 (부호-불변 & 비전이 안전성)** | **Aligned($+b$)** 및 **Opposite($-b$)** 모두에서 `N1`이 `Blocked`를 상회(특히 Opposite에서 `Copy` 붕괴 대비 압도적 우위), 동시에 **Independent/Table/Null** 세계에서 `Blocked` 대비 유의미한 열화 없음 | 부호-불변 표현·계량 활용 및 안전 비전이 |
| **C4** | **새로운 지식 형성의 촉진 (Parent-OFF $V_{\text{form}}$)** | $g_{\text{read}}=0$(부모 삭제) 독립 평가에서 `N1-Compiled` 자녀가 동일 예산 `Blocked`, `Wrong-Parent`, `Unrelated-Parent`, `Sham-Parent`, `Copy`를 모두 상회 | 부모 조건부 쓰기/승격에 의한 **내용 특이적** 자녀 형성 촉진 |
| **C5** | **3세대 재귀적 지식 성장 (Grandparent-Deleted $K_1 \to L_2 \to K_2 \to L_3 \to K_3$)** | 조부모 $K_1$ 완전 삭제 후, $K_2^{\text{inline}}$만 받은 3세대 학습기 $L_3$가 `Blocked`, `N1 from Blocked-K2`, `Child-Swap(동일 조부모, 다른 자녀 고유 법칙)`을 모두 상회 | 3세대 매개 재귀 성장 (무한 자기개선 아님) |
| **C6** | **발전한 학습 능력의 독립 전이 (Rule-Only Transfer)** | Donor에서 학습·동결한 느린 규칙 $\theta$ + 결정화된 연산자 생성 기제를 새로운 무작위 초기 상태·미관측 법칙 가족(`F_transfer`)으로 이전하여 `Scratch`, `Fixed Delta`, `MAML`, `Raw Replay` 대비 초기 학습곡선 AUC 개선 | 학습 규칙 및 생성 연산자 전이 (일반 지능 아님) |
| **C7** | **발전한 학습 능력의 추가 계산·탐구 확장 (Phase 2)** | N1 인식적 분산 $\Phi^\top \Sigma_{\text{BMA}} \Phi$ 기반 능동 행동 선택이 동일 상호작용 예산의 무작위 행동 및 고정 엔트로피 탐색 대비 법칙 식별 MSE를 유의하게 단축 | 지식 $\to$ 능동 탐구(P08/P18-C) 전환 |

> **Phase 1(최소 DEV) 필수 범위**: **C1, C3, C4, C5**와 **C6(규칙 전이 파일럿)**.
> **Phase 2(후속 DEV) 범위**: **C2(비세대 연속 생애)**, **C7(자율 능동 탐구)** 및 **N3(형식 검증 커널 P18-F)**.

---

## 2. 실험 환경 명세 (Astra 001 F1 SNR 붕괴 결함 수정 포함)

> **선행 감사 발견 반영(`exp06`)**: Astra 001의 원 F1 방정식($0.4 \times 0.25 = 0.10$ 행동 이득 + $g_2(a)-g_2(a/2)$ 차분)은 3세대 행동 효과 분산이 `0.000771`로 붕괴하여 관측+잠재 잡음(`0.02^2`)에 매몰되는 **SNR 붕괴 결함**과 1세대 선형 중복성($g_1(a)=sa$)이 확인되었다. 따라서 본 계약은 모든 양성 가족이 **행동 효과 SNR $\ge 30$**이면서 **1세대부터 비자명 비선형 구조**를 갖도록 보정된 평가자 전용(`EVALUATOR_ONLY`) 환경을 사용한다.

### 2.1 양성 가족 (Positive Worlds — 재귀적 구조 존재)

모든 양성 세계는 $o_t \in \mathbb{R}$, $a_t \in [-1, 1]$이며, 법칙 매개변수 $(s, b, c, \omega)$는 **독립 부호**를 갖는다($s \in \{-1, +1\}$, $b, c \sim \mathrm{Uniform}(\{-1,+1\}) \times \mathrm{Uniform}([0.75, 1.35])$). 환경 식과 매개변수는 **학습 API에 절대 노출되지 않는다**.

| 가족 ID | 세대별 전이 동역학 (`EVALUATOR_ONLY`) | 검증 목표 및 분리 특성 |
|---|---|---|
| **W1: Compositional Wave-Drive (N1 주 시험)** | $q' = 0.55 q + 0.35 h_g(a) + \epsilon$, $o' = q' + \xi$ ($\epsilon,\xi \sim \mathcal{N}(0, 0.015^2)$).<br>• $h_1(a) = s \sin(\omega a)$ ($\omega \sim U[3.2, 4.4]$)<br>• $h_2(a) = b\,[0.8\tanh(2 h_1(a)) + 0.5 h_1(a)^2]$<br>• $h_3(a) = c\,[0.9 h_2(a) + 0.6 h_2(a)^2]$ | 비자명 주파수 $\omega$와 중첩 비선형 합성 + **독립 부호 $b, c$**. Level-0 `Copy`는 $b<0$에서 붕괴하며, N1의 연산자 승격만 $O(1)$ 표본으로 $h_2, h_3$를 학습 가능. |
| **W2: Partially Observable Mode-Switch (부분관측 비선형)** | 숨은 모드 $z \in \{-1,+1\}$, $p_{\text{flip}} = \sigma(1.8 a + 0.6 q)$, $z' = -z$ w.p. $p_{\text{flip}}$.<br>$q' = \tanh(0.55 q + 0.45 z' f_g(a) + 0.15 z) + \epsilon$, $o' = q' + \xi$ ($\sigma=0.015$).<br>• $f_1(a) = s \tanh(2.5 a + 0.5 s a^2)$<br>• $f_2(a) = b\,[0.7 f_1(a)^2 + 0.6 f_1(a)]$<br>• $f_3(a) = c\,[0.8 f_2(a) + 0.5 \tanh(2 f_2(a))]$ | 숨은 이산 상태 추론(GRU 필수) + 비선형 합성 + 독립 부호 $b, c$. |
| **W3: Parameter-Symmetry Subspace (N1 vs N2 분리 진단)** | $d_{\text{obs}}=4$ 또는 4-step 지연 관측 벡터 $x_t \in \mathbb{R}^8$에서 $y_g = \langle w_g, x_t \rangle + \xi$. $w_1 \sim \mathcal{S}^7$, $w_2 = b (R w_1)$ ($R^\top R = I$, $w_1^\top R w_1 = 0$), $w_3 = c (R w_2)$. | `exp03` 분리 정리의 신경망 검증: 직교 회전 대칭에서는 **N2(가중치 계량)**가 N1(스칼라 폐포)을 능가해야 함. 두 원리의 적용 경계를 실험적으로 지도화. |
| **W4: B-006 Legacy Drive/Switch (역호환 비교)** | B-006과 동일한 Drive/Switch(Aligned vs Opposite vs Independent) 동역학 | B-005/B-006 대비 **Pair 손실 0**에서의 단일 궤적 개선 및 Opposite 붕괴 해소를 직접 대비. |

### 2.2 음성 및 역효과 대조 세계 (Negative & Adversarial Worlds — 필수 포함!)

| 대조 세계 ID | 정의 | 기대 결과 (반증 조건) |
|---|---|---|
| **W_OPP (반대 부호 강제)** | W1/W2에서 $b < 0$ (부모와 정반대 부호)만 격리 집계 | `N1`은 `Blocked`를 **엄격히 상회**해야 함 (단순 방어가 아니라 긍정적 전이!). `Copy`는 열화. |
| **W_IND (세대 독립 법칙)** | 각 세대마다 주파수·함수형이 완전히 독립 추출된 법칙 ($I(f_2; f_1) = 0$) | `N1`은 `Blocked`와 실질 동등성 범위 내($\Delta \text{MSE} \le +0.002$). NIG BMA $\pi_{\text{op}}$ 자동 하락. |
| **W_TABLE (독립 유한 전이표)** | 7상태 × 5행동 무작위 전이표, 세대마다 독립 재추첨 | 통계적 선험 외 부모 내용 특이 이득 $\approx 0$. |
| **W_NULL (IID Null)** | $o' \sim \mathrm{Uniform}[-1, 1]$ (행동·과거·부모와 완전 독립, 큰 미지 분산 $1/3$) | N1 행동 효과 예측 RMS $\approx 0$ (Null MSE가 `Blocked` 이하), NIG 사후 $\pi_0(\mathcal{M}_0)$ 지배적 상승. |
| **W_MISLEAD (오도/지연 반례)** | 세대 초반 8스텝은 부모 법칙을 따르다 9스텝부터 법칙이 급변하거나 반전 | Phase 2 연속 모드에서 반례 탐지 후 8스텝 내 신속 수정(정적 RLS 대비 우월). |

---

## 3. 대조군 및 인과 개입 매트릭스 (Decisive Controls & Interventions)

### 3.1 독립 훈련 모델군 (Arms)
모든 Arm은 **동일한 root별 환경 시드, 동일한 원시 경험 수, 동일한 최대 느린 파라미터 상한($\le 3,600$)**을 공유한다.

1. **`N1_Exact`** (주 후보): `DC-OPL-Core` (NIG 4-모델 BMA + 부모 연산자 승격 + Parent-OFF 컴파일, 3세대 exact 역전파).
2. **`N1_Cut`**: `N1_Exact`와 동일하나 세대 경계에서만 `.detach()` (장기 다세대 신용 할당의 기여 분리).
3. **`N1_Blocked`**: `N1_Exact`와 동일하나 $g_{\text{write}} \equiv 0$ (부모 연산자 완전 차단 — 주 기준선).
4. **`N1_Compositional` ($g_{\text{read}}=1$)**: 컴파일 없이 질의 시에도 부모 연산자를 직접 호출 (직접 합성 vs 독립 형성 $V_{\text{form}}$ 분리).
5. **`N2_Exact` & `N2_Blocked`**: `SR-PGM` PSD 계량 전이 병렬 후보 (W1/W2/W3에서 N1과 직접 교차 비교).
6. **강한 외부 대조군 (Same Experience Budget)**:
   - **`B006_Delta_NLL`**: 기존 PM-ASTRA B-002/B-006 Delta Fast-Weight (단일 궤적 NLL-only — 공정 비교).
   - **`B006_Delta_Pair`**: 기존 PM-ASTRA B-006 (인간 지정 `Pair` 손실 포함 — **특권 목적함수 상한 참고군**, 출처 `HUMAN_SPECIFIED_PRIOR` 명시!).
   - **`Copy_Init`**: 직전 세대 빠른 가중치 직접 승계 ($W_0 = W_{\text{parent}}$, 쓰기 부모 차단).
   - **`Raw_Replay`**: 동일 총 전이 수 + 이전 세대 원시 경험 버퍼 재생 대조(비트/메모리 상한 및 추가 계산량 별도 기록).
   - **`Std_GRU_Adam`**: 표준 GRU(동일 파라미터 수) + 온라인 SGD/Adam 적응.
   - **`MAML_Inner3`**: 3-step gradient inner loop MAML (동일 인코더 구조).
   - **`Fixed_Delta_Linear`**: 고정 1차 Delta Rule (2차 NIG 정밀도의 순수 기여 분리).
   - **`Batch_Ridge_Ref`**: 동일 원시 궤적 위의 배치 Ridge 회귀 참고 하한(`EVALUATOR_ONLY` 참고선).

### 3.2 동결 체크포인트 인과 개입 배터리 (P17 Causal Interventions)
동일한 훈련 완료 `N1_Exact` 체크포인트에서 추가 훈련 없이 아래 개입을 실행한다:
- **G2 개입**: `Related`, `Blocked (g_w=0)`, `Wrong-Parent` (반대/다른 주파수에서 자연 학습한 부모), `Unrelated-Parent` (독립 세계 부모), `Sham-Parent` (노름·RMS 일치 위상 교란/직교 회전 $U w_{\text{inline}}$), `Restore` (차단 복제본에 원본 $\mathcal{O}_1$ 복원 시 정확 동치 확인).
- **G3 매개 개입**: 조부모 $\mathcal{O}_1$ 완전 삭제 후:
  - `K3[K2_from_N1]` vs `K3[K2_from_Blocked]` (1세대가 형성한 2세대 품질의 3세대 매개 효과!)
  - `K3[K2_ChildSwap]` (동일 조부모 $s, \omega$이나 서로 다른 자녀 법칙 $b'$ 또는 다른 비선형형에서 형성된 $K_2$ 이식!)
  - `K3[K2_Unexperienced_Copy]` ($E_2$ 미경험 복사 부모 $\mathcal{O}_1$을 그대로 $E_3$에 투입 — 단순 조부모 복사 설명 배제!)
- **독립 규칙 전이 (Rule-Only Transfer)**: Donor에서 학습·동결한 $\theta$만 새 무작위 세계/가족으로 이전(`W1 -> W2` 및 `W2 -> W1` 교차 전이).

---

## 4. 정보 경계 및 8대 경로 유입 감사 규약 (P18 Audit)

| 감사 경로 | 금지 사항 (위반 시 즉시 무효화) | 자동 검증 게이트 |
|---|---|---|
| `data` | 평가용 시드·미래 세대 데이터·대체 행동 포크의 훈련 유입 | `G6_INFO_BOUNDARY` (미래 변조 시 과거 0차) |
| `prompts` | (비언어 Core — 해당 없음, 언어 힌트 0) | 입력 텐서 스칼라 $(o_t, a_{t-1})$ 고정 검증 |
| `teacher_signals` | 오라클 함수값, 참 계수 $(s,b,c,\omega)$, 정답 $h_g(a)$ 제공 금지 | 오직 원시 다음 관측 $o_{t+1}$만 손실/갱신에 사용 |
| `rewards` | `Pair` 대조 손실 등 환경 리셋 분기 요구 목적함수 금지 (주 Arm) | 단일 궤적 NLL 손실 해시 감사 |
| `model_initialization` | 사전학습 가중치, 환경 주파수/계수 하드코딩 금지 | Cold-Start Xavier 초기화 + 시드 원장 |
| `memory` | 질의 중 빠른 상태 오염, 부모 삭제 평가 시 숨은 부모 포인터 잔존 | `G3_QUERY_IMMUTABLE`, `G4_PARENT_OFF_ISO` |
| `training_loss` | 평가 스트림이나 held-out 행동쌍을 메타 손실에 포함 금지 | 훈련/평가 RNG 스트림 완전 분리 및 SHA-256 기록 |
| `evaluation_path` | 평가자 전용 숨은 상태 포크(`EVALUATOR_ONLY`)의 학습기 접근 | 격리 평가 함수 인터페이스 검사 |

---

## 5. 예산, 시드 분리 및 통계적 반증 기준

### 5.1 개발(DEV) vs 독립 확증(Confirmation) 엄격 분리
- **CPU Smoke**: 2 roots (`270001..270002`), W1/W2, 4 windows, batch 2 — 기능·재현·해시 검증 전용 (**과학적 성능 결론 금지**).
- **Phase 1 DEV (개발 단계)**:
  - **시드**: `DEV_ROOTS = [271001 .. 271008]` (**8개 독립 root** — 기존 B-001~B-008의 4 roots보다 통계적 검정력 2배 강화!).
  - **창 및 전이 예산**: 각 Job당 80 outer windows × batch 4 lineages × 3 generations × ($T_{\text{sup}}=24$ + $T_{\text{qry}}=24$) = $46,080$ transitions/job (또는 B-006 대비 공정 비교용 100 windows × $T_{\text{sup}}=32, T_{\text{qry}}=32$). 실제 CPU/GPU wall time, peak RAM/VRAM, 추정 MAC을 전 Arm 동일 원장에 기록한다.
  - **평가**: Milestone `0 / 20 / 40 / 80`, 각 root당 16개 미관측 법칙 × 세대별 32개 counterfactual action pairs (절반 in-support $|a|\le 0.65$, 절반 OOD $|a|\in[0.70, 0.95]$).
- **독립 확증 (Confirmation — 향후 별도 승인 후 단 1회 실행)**:
  - 코드·하이퍼파라미터·환경 생성기·판정 식을 SHA-256 동결한 뒤, **미공개 신규 시드 `CONFIRM_ROOTS` ($\ge 24$개 독립 root)** 및 미공개 계수/주파수 구간에서만 수행한다. DEV 결과로 하이퍼파라미터를 수정한 뒤 같은 DEV 시드로 확증을 선언하는 것을 엄격히 금지한다.

### 5.2 정량적 주 지표 및 반증 조건 (Falsification Criteria)
주 지표는 지원 시점 $t \in \{4, 8, 12, 16, 24\}$에서의 held-out **행동 효과 MSE 정규화 사다리꼴 학습곡선 면적(AUC)** 및 최종 시점 MSE, 부호 일치율(Sign Acc), 관측 NLL이다.

- **공동 개발 지지 기준 (`SUPPORTED_DEV`, 모든 조건 동시 충족 필요)**:
  1. **C1 통과**: W1 및 W2에서 `N1_Blocked` 및 `N1_Exact` 모두 `Zero-Contrast` 대비 행동 효과 MSE $\ge 50\%$ 감소(단일 궤적 NLL-only, Pair 손실 0).
  2. **C3 통과 (부호-불변 & 비전이 안전)**:
     - W1/W2의 **Aligned**와 **Opposite** **모두**에서 `N1_Exact` AUC < `N1_Blocked` AUC (root-paired 부호/부트스트랩 95% 신뢰구간 상한 $< 0$, 최소 6/8 roots 이상 승리).
     - **W_IND** 및 **W_NULL**에서 `N1_Exact`가 `N1_Blocked` 대비 사전 지정 동등성 마진($+0.002$ MSE 또는 $+0.02$ nats) 이내이며, Null에서 NIG $\pi_0(\mathcal{M}_0) > 0.40$ (또는 Action MSE $\le$ Blocked).
  3. **C4 통과 (Parent-OFF 내용 특이성)**: $g_{\text{read}}=0$ 독립 평가에서 `N1_Exact(Related)`가 `N1_Blocked`, `Wrong-Parent`, `Unrelated-Parent`, `Sham-Parent`, `Copy` (균형 Aligned+Opposite 기준)를 모두 유의하게 상회.
  4. **C5 통과 (3세대 재귀 매개)**: 조부모 삭제 후 `K3[K2_from_N1]`가 `K3[Blocked]`, `K3[K2_from_Blocked]`, `K3[ChildSwap]`을 모두 상회(W1/W2 중 최소 주 합성 가족 W1에서 7/8 roots 이상, W2에서 방향 일치).
  5. **P17 통과**: `Restore` 오차 $< 10^{-5}$(FP32), 전 root 원장 완결률 100%, NIG 사후 $\pi_{\text{op}}+\pi_{\text{joint}}$가 Related > Unrelated/Null을 유의하게 분리.
- **즉시 반증 조건 (`FALSIFIED_DEV`)**:
  - Opposite 세계에서 `N1_Exact`가 `N1_Blocked`보다 악화(부호-불변성 이론 붕괴), **OR**
  - `N1_Exact`의 이득이 `Sham-Parent` / `Unrelated-Parent` / `Copy`에 의해 재현됨(내용 특이성 부재), **OR**
  - 부모 삭제($g_{\text{read}}=0$) 컴파일 시 형성 이득이 0 이하로 소멸(단순 직접 합성만 성립, 재귀 형성 실패), **OR**
  - `K3[K2_from_N1]`가 `K3[K2_from_Blocked]` 및 `K3[ChildSwap]`을 상회하지 못함(2세대 전이에 그침, 3세대 재귀 미성립).

### 5.3 다중성 보정 및 상태 등급
- 확증 단계에서는 1차 대비 목록(C1, C3-Aligned, C3-Opposite, C3-Null, C4, C5-W1, C5-W2)을 사전 동결하고 **Holm-Bonferroni** 또는 **root-cluster 재표집 max-statistic**으로 다중 검정을 보정한다.
- 모든 보고는 다음 등급을 엄격히 구분한다: `THEORY_PROPOSED` / `NOT_IMPLEMENTED` / `NOT_EXECUTED` / `MECHANISM_PASS` / `SMOKE_ONLY` / `DEVELOPMENT_ONLY` / `SUPPORTED_DEV` / `FALSIFIED_DEV` / `INCONCLUSIVE` / `독립 확증 완료`.
