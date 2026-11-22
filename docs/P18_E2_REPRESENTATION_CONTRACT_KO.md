# ProtoMind-Growth P18-E2 — 자율 관계 표현 생성 연구 및 측정 계약서 (Contract & Dev Only)

**문서 상태**: `CONTRACT_AND_DEV_ONLY_NOT_FROZEN_CONFIRMATION`  
**연계 모듈**: `p18_v8/e2_contract.py`  
**목적**: P18-v8의 지식 보존 안정화가 확증된 이후, 인간이 미리 제공한 1D 축정렬 임계값 가설 공간을 넘어 Core가 경험만으로 다변수 조건·비선형 관계 표현을 자율 생성하는 6단계(E2) 연구로 안전하게 진입하기 위한 **독립 측정·누출 방지·통계 계약**을 사전 명세한다.

---

## 1. E2 핵심 연구 질문

> **Core가 사람에게서 미리 제공받은 1D 축정렬 임계값 규칙을 넘어, 1D 모델의 잔차 실패(residual failure) 경험만으로 새로운 다변수 조건(AND/XOR)이나 연속 비선형 상호작용 표현을 스스로 합성하고, 이를 구별 실험·독립 관측 예측·미경험 목표 일반화에 인과적으로 활용할 수 있는가?**

---

## 2. 후보 세계군과 거짓 복잡성(False Complexity) 통제

환경 생성에 사용한 법칙 명세(`E2HiddenInteractionSpec`)는 평가자 전용이며 Core에 절대 전달하지 않는다. Core의 입력은 숫자 관측 벡터 `obs: list[float]`, 허용 행동 수, 숫자 목표 `(target_sensor, desired_sign, horizon)`으로 엄격히 제한한다.

| 세계 유형 | 숨겨진 관계 (평가자 전용) | 과학적 검증 목적 |
|---|---|---|
| `E2_CONJUNCTION_AND` | $\Delta \cdot \mathbf{1}[x_{s_1} \ge c_1 \land x_{s_2} \ge c_2]$ | 2개 센서의 동시 조건 결합 (단일 1D 임계값으로는 불완전 설명) |
| `E2_XOR_INTERACTION` | $\Delta \cdot (\mathbf{1}[x_{s_1} \ge c_1] \oplus \mathbf{1}[x_{s_2} \ge c_2])$ | **순수 XOR**: $s_1, s_2$ 각각의 1D 주변 효과(marginal signal)가 **0** → 탐욕적 1D 분할로 발견 불가 |
| `E2_BILINEAR_PRODUCT` | $\gamma \cdot x_{s_1} \cdot x_{s_2}$ | 연속 비선형 곱 상호작용 (이산 임계값의 계단 근사 한계 검증) |
| `E2_SIMPLE_1D_CONTROL` | 단순 1D 임계값 법칙 | **거짓 복잡성 통제**: 1D로 충분할 때 불필요한 2D/비선형 규칙을 합성하지 않는지 검증 |
| `E2_NULL_NOISE_CONTROL` | 순수 잡음 (+ 적대적 Null) | **거짓 승인 통제**: 구조가 없을 때 2D/비선형 과적합 규칙을 승인하지 않는지 검증 |

---

## 3. 필수 4대 대조군 및 출처(Provenance) 엄격 분리

### 3.1 대조군 구성
1. **`E2_A0_FIXED_1D`**: 기존 고정 1D 축정렬 가설 공간 Core (P18-v8 기준선).
2. **`E2_A1_EXPANDED_NO_Q`**: 확장된 다변수/비선형 표현 공간을 제공받았으나 **질문 생성 경로를 차단**한 Core.
3. **`E2_A2_CORE_SYNTHESIS`**: Core가 1D 모델의 잔차 실패 부분공간에서 새로운 복합 표현 후보를 자체 생성하고, 구별 질문을 통해 사분면 개입을 수행하는 탐구 Core.
4. **`E2_A3_STRONG_QFREE_MODEL_SELECT`**: 동일한 합성 문법 위에서 질문 객체 없이 정보 기준(BIC/CV)·구조 탐색으로 모델을 선택하는 **강력한 질문 없는 기준선**.

### 3.2 인간 사전 목록 대 Core 자율 생성의 엄격한 분리
- 사람이 미리 작성한 다변수 후보 템플릿 목록(예: `["AND", "XOR", "x1*x2"]` 열거형 라이브러리)에서 선택하는 구현은 반드시 **`HUMAN_PREDEFINED_MULTIVAR_LIBRARY`** 출처 태그를 부여하며, 이를 Core의 자율 표현 생성으로 보고하지 않는다.
- **`CORE_RESIDUAL_COMPOSITE_SYNTHESIS`** 태그는 오직 (i) 기존 1D 가설의 잔차 실패 구간을 Core가 스스로 분할·식별하고, (ii) 해당 잔차에 대해 다른 센서 조건 또는 연속 기저 조합을 하향식(bottom-up)으로 합성하며, (iii) 독립 전향적 표본으로 기존 1D 천장 대비 통계적 우위를 입증한 경우에만 허용한다.

---

## 4. 1차 평가 지표 (표현 생성 횟수 배제)

단순한 신규 표현 생성 개수나 내부 점수 증가는 성공으로 인정하지 않는다. 모든 검정은 독립 세계 단위로 수행한다.

1. **1D 이론 천장 대비 독립 관측 예측 개선 (`heldout_mse_gain_over_best_1d_ceiling`)**: 평가자가 계산한 사분면 균형 독립 관측에서의 최적 1D 임계값 MSE 천장(`compute_best_oracle_1d_ceiling`)을 Core의 신규 표현이 유의하게 하회하는가?
2. **개입 정확도 (`ood_quadrant_intervention_accuracy`)**: 신규 표현에 근거해 Core가 2개 센서를 동시에 목표 사분면으로 조향·개입할 수 있는가?
3. **미경험 목표 일반화 (`downstream_unseen_goal_success_gain`)**: `ALLOW` 대 `DENY` 대 `E2_A0_FIXED_1D` 비교에서 다단계 목표 달성이 유의하게 향상되는가?
4. **거짓 복잡성 및 거짓 승인 통제**: `E2_SIMPLE_1D_CONTROL`에서 과잉 2D 합성률, `E2_NULL_NOISE_CONTROL` 및 적대적 Null에서 세계별 거짓 승인율(Clopper-Pearson 95% 상한 ≤ 1%).

---

## 5. 미해결 문제 및 향후 E2 동결 진입 조건

### 미해결 과학적 과제
1. **순수 XOR 탐색의 냉시동(Cold-Start) 문제**: `E2_XOR_INTERACTION`은 모든 단일 센서 주변 상관과 1D 분산 설명력이 0이므로, 1D 잔차 실패만으로는 어느 센서 쌍 $(s_1, s_2)$을 조합할지 탐색 공간이 $O(W^2)$로 커진다. 다중검정 폭발($\binom{W}{2}$ 쌍 × 사분면 분할) 하에서 거짓 승인을 1% 이하로 유지하는 표본 효율적 탐색 메커니즘이 필요하다.
2. **과적합과 파르시모니(Parsimony)**: 2D 분할은 1D보다 자유도가 커서 소표본에서 항상 훈련 MSE가 낮아진다. 전향적 페어드 e-process가 2D 대비 최적 1D 기저선(nested null $H_0: \text{1D suffices}$)을 직접 기각하도록 확장되어야 한다.

### E2 독립 확증 동결 전 필수 관문
- [ ] P18-v8의 기능적 지식 보존율 독립 확증(목표 ≥ 90%, 하한 CI ≥ 80%) 및 기존 v7 능력 무회귀 확인.
- [ ] 모든 E2 Core 모듈에 대한 정적 AST + 서브프로세스 IPC 누출 감사 100% 통과.
- [ ] `E2_XOR_INTERACTION` 및 `E2_BILINEAR_PRODUCT`의 1D 천장 검증 완료.
- [ ] `E2_A0`, `E2_A1`, `E2_A3` 대비 보수적 수축 사전 검정력 ≥ 80% (Holm FWER 0.05) 확보 후 별도 시드 구간 `[5e12, 6e12)`에서 독립 동결.
