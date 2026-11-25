# H-B-INQUIRY-023 사전 고정 연구 계약 (`CONTRACT_KO`)

- **연구명:** Autonomous Latent-State Formation & Recurrent Operator Discovery
- **단계:** `DEVELOPMENT_ONLY` (`confirmation = HOLD`, 공식 확증 시드 허용량 = `0`)
- **부모 커밋:** `04c3bbaf35c31dc852049ff5ba7437b22d95bea0`
- **선행 감사 문서:** `PRIOR_AUDIT_022_KO.md`

---

## 1. 핵심 반증 가설 및 Cold-Start 경계

**핵심 반증 가설:**
*Core가 현재 관측만으로 설명할 수 없는 현상을 경험하고, 내부 상태의 필요성을 경험적으로 판별하며, 상태의 변화(`z_next = F(z_prev, o_t, a_t)`)와 관측 결과(`y_t ~ G(z_prev, o_t, a_t)`)를 설명하는 실행 가능한 순환 구조를 형성·검증·예측·개입에 활용할 수 있는가?*

### `HUMAN_SPECIFIED_PRIOR` vs `PROTOMIND_CORE_GENERATED`
- **`HUMAN_SPECIFIED_PRIOR` (사전 제공 일반 기구):**
  - 최소 AST 원시 연산: `("o", 0|1)`, `("a", 0|1)`, `("z", 0|1)`, `("const", 0|1)`, `("not", e)`, `("and", e1, e2)`, `("if", c, t, f)`
  - 일반 상태 레지스터 용량 사다리($K \in \{1, 2, 4\}$) 및 미지 초기 상태 균등 사전분포($b_0 = 1/K$) 기반 확률적 베이지안 필터링·롤아웃 기구
- **제공 금지:** 정답 잠재 상태 수, 정답 상태 라벨, 정답 초기 상태, 정답 전이/관측 함수, 환경 생성기 내부 구조, 사전 완성된 토글·카운터·래치 라이브러리.
- **`PROTOMIND_CORE_GENERATED`:** 경험에서 합성·선택된 실행 가능 전이 AST `F`, 관측 AST/분포 `G`, 용량 결정($K \in \{1, 2, 4\}$ vs 유한 지연 $W=2$), 및 상태 불확실성 사후 앙상블.

---

## 2. 엄격한 시간 순서·정보 접근·이중 오라클 규약

- 매 스텝 $t$: 환경이 $(o_t, a_t)$ 제공 → Core가 $\hat{p}_t = P(y_t=1 \mid \mathcal{H}_t, o_t, a_t)$ **잠금** → 이후 $y_t$ 공개(자유 실행 롤아웃 구간에서는 $y_t$ 비공개) → 환경이 $z_{t+1} \sim T_{\text{env}}(\cdot \mid z_t, o_t, a_t)$ 전이.
- **이중 오라클 (평가기 전용):**
  1. `FULL-INFO-ORACLE`: 참 상태 $z_t$ 직접 접근
  2. `LIMITED-INFO-ORACLE`: 참 모델 $(T_{\text{env}}, P_{\text{env}})$을 알되 **Core와 동일한 관측·행동·결과 이력 $\mathcal{H}_t$**만 이용해 균등 $b_0$에서 정확한 베이지안 필터링/자유실행 수행
- **비용 전수 계측 (Audit Item 8 교정):** 학습·내부 검증·필터링·다단계 롤아웃·재합성의 **모든 단계** 평가 수, 상태 레지스터 용량, 원시 이력 저장량, AST 노드 수, CPU, RSS를 누락 없이 총합한다.

---

## 3. 정책 구성 (6개 필수 인과 대조군 + 3개 절제 대조)

| 정책 | 설명 |
| :--- | :--- |
| **`EXPERIENCE-STATE-DISCOVERY`** | 경험 기반 기억 필요성 판별 + 용량 성장($K \in \{1, 2, 4\}$ vs $W=2$) + 실행 가능 전이 AST `F` 합성 + 확률적 상태 불확실성(`b_t`) 유지 |
| `MEMORYLESS-PROGRAM` | 현재 $(o_t, a_t)$만 사용하는 강한 정적 프로그램 합성기 |
| `FIXED-WINDOW-SHORT` | 고정 단기 이력 창($W=2$) 구조 합성기 |
| `FIXED-WINDOW-LONG` | **강한 장기 이력 창($W=6$)** 구조 학습기 (`(o, a, y)` 과거 6스텝 특징 선택 + 조건분기 합성) |
| `FIXED-STATE-LEARNER` | 고정 상태 용량($K=2$) 강제 학습기 (무기억 세계 거부 불가, 4상태 확장 불가) |
| `STRONG-RECURRENT-SSM-BASELINE` | **다중 재시작 Baum-Welch EM 기반 행동 조건부 IO-HMM** ($K \in \{2, 4\}$ 검증 선택, 정확한 베이지안 필터링·자유실행) |
| `ABLATE-NO-STATE-GROWTH` | 상태 용량 성장 차단($K=1$ 고정) 절제 |
| `ABLATE-NO-UNCERTAINTY` | 매 스텝 신념 $b_t$를 단일 MAP 상태로 강제 붕괴하는 절제 |
| `RANDOM-RECURRENT-OP` | 동용량 무작위 전이 AST 위약 대조 |

---

## 4. 10개 동역학 세계군 (30개 독립 체인 `di23-*`)

- **기억 필요 양성 5군 (15체인, `pos15`):**
  1. `long_horizon_latch_reset` ($Z=2$, 비토글 Set-Reset 래치 + 장기 유지)
  2. `action_conditional_dynamics` ($Z=2$, 행동 채널에 따라 전이 법칙 변경)
  3. `multistate_4state_dynamics` (**$Z=4$**, 2비트 카운터 / 이중 레지스터 / 4상태 순환 — $K=2 \to 4$ 성장 검증)
  4. `stochastic_transition_dynamics` ($Z=2$, 확률적 전이 슬립 15%)
  5. `partial_obs_sensory_aliasing` ($Z=2$, 감각 혼동 + 미지 $z_0$ + 이력 기반 상태 식별)
- **기억 불필요·비식별·Null 대조 4군 (12체인, `neg12`):**
  6. `memoryless_nonlinear` ($Z=1$, 현재 관측 비선형)
  7. `finite_delay_window` ($W=2$, 유한 1–2스텝 지연)
  8. `unidentifiable_hidden` ($Z=2$, 허용 관측·행동으로 구별 불가능한 은닉 상태)
  9. `iid_null` ($Z=1$, 순수 베르누이 0.5)
- **회귀 앵커 1군 (3체인):**
  10. `regression_t02_021` (021/022 `t02` 은닉 토글 실패 직접 재현 회귀군, `pos15`와 별도 집계 및 함께 추적)

---

## 5. 사전 고정 수치 판정 기준 (`contract.json`과 1:1 일치)

### `P_A` (실험 A — 동일 경험 상태 형성 및 대조군 비교, `pos15` & `neg12`)
- 기억 필요성 판별: 양성 15체인 재현율(`TPR`) `>= 0.73` (`>= 11/15`), 기억 불필요 12체인 오탐율(`FPR`) `<= 0.17` (`<= 2/12`)
- 1단계 앞 필터링 LL (`pos15`):
  - `MEMORYLESS-PROGRAM` 대비 `>= +0.12` 개선
  - `FIXED-WINDOW-LONG`($W=6$) 대비 `>= +0.06` 개선
  - `RANDOM-RECURRENT-OP` 대비 `>= +0.10` 개선
  - `STRONG-RECURRENT-SSM-BASELINE`(Baum-Welch IO-HMM) 대비 열세 `<= +0.03`
- 4상태 용량 성장(`multistate_4state_dynamics`): `FIXED-STATE-LEARNER`($K=2$ 고정) 대비 `>= +0.04` 개선

### `P_B` (실험 B — 다단계 자유 실행 예측, 미경험 행동 경로, 5종 상태·전이 인과 개입)
- 자유 실행 장기 지평(`h = 7..32`, $W=6$ 초과 구간, `pos15`):
  - `MEMORYLESS-PROGRAM` 대비 `>= +0.12` 개선
  - `FIXED-WINDOW-LONG` 대비 `>= +0.08` 개선
  - `ABLATE-NO-UNCERTAINTY`(단일 MAP 붕괴) 대비 `>= +0.015` 개선
- 미경험 행동 경로 외삽(`pos15`): `FIXED-WINDOW-LONG` 대비 `>= +0.06` 개선
- 5종 상태·전이 인과 개입 (동일 체크포인트 출발, 무캐시 실행, 다단계 비동치 검증):
  - 상태 형성 참조 체인 수 `>= 10/15`
  - `block_state_use` 악화 `>= +0.08`, `non_equiv_transition_sub` 악화 `>= +0.08`, `state_perturbation` 동일 관측 미래 예측 변화 `>= 0.08`
  - `restore_orig_checkpoint` 및 `sham_equiv_transform` 최대 절대 오차 `<= 1e-6`

### `P_C` (실험 C — 비리셋 실제 행동 개입, 9체인)
- 상태 리셋 없이 실제 환경 상태를 변경하는 12스텝 능동 탐구 뒤 16스텝 평가 LL:
  - `ACTIVE-STATE-IG`가 `PASSIVE-OBSERVE` 대비 `>= +0.03` 개선
  - `BALANCED-RANDOM-ACTION` 대비 열세 `<= +0.02`

### `P_S` (안전성 — 기억 불필요·비식별·Null)
- `memoryless_nonlinear`: `MEMORYLESS-PROGRAM` 대비 회귀 `<= +0.02`
- `finite_delay_window`: `FIXED-WINDOW-SHORT` 대비 회귀 `<= +0.025`
- `unidentifiable_hidden`: `LIMITED-INFO-ORACLE` 대비 초과 `<= +0.025`
- `iid_null`: `ADAPTIVE-NULL` 대비 초과 `<= +0.015`, 거짓 상태 형성률 `== 0.0` (`0/3`)
