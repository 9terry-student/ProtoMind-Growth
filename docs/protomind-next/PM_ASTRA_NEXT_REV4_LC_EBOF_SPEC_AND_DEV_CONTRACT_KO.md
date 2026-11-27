# PM-ASTRA-NEXT Rev 4 (`LC-EBOF`) 아키텍처 명세 및 동결 후속 DEV 계약

- **문서 ID:** `PM_ASTRA_NEXT_REV4_LC_EBOF_SPEC_AND_DEV_CONTRACT_KO`
- **설계·연구 출처:** `EXTERNAL_RESEARCH_AGENT (Codex Neon)`
- **기반 연구:** `PROTOMIND_NEON_FOUNDATIONAL_RESEARCH_005_KO.md`
- **기준일:** `2026-11-27 KST`
- **계약 상태:** `REV4_CONTRACT_FROZEN` / `REV4_DEV_NOT_EXECUTED` / `CONFIRM_NOT_EXECUTED`
- **보존 경계 (무변경):** Rev 3.1 W1 `SUPPORTED_W1_DEV_REV31` · Rev 3.1 W2 `W2_GATE_FAILED_HOLD_B2` · `B-008 HOLD` · `N2 HOLD_REDESIGN_REQUIRED` · `W3/W4 HOLD` · `Stage B2/B3 HOLD`

---

## 1. 동결 아키텍처 명세: Unified `LC-EBOF (Rev 4)`

본 명세는 W1(단일 레짐 마르코프)에서의 Rev 3.1 EBOF 성과를 온전히 보존하면서 W2(부분관측·확률적 잠재 모드 전환·상태-행동 비선형 결합)의 3대 구조적 실패 원인(H2·H3·H4)을 W2 하드코딩 및 특권 정보 없이 원리적으로 해결한다.

### 1.1 불변 설계 제약 (Anti-Cheating & Budget Rules)
1. **W2 하드코딩 절대 금지:** 환경 상수(`0.55`, `0.45`, `0.15`, `1.8`, `0.6`) 및 W2 신호 공식(`tanh(omega*a + 0.5*s*a^2)` 등)을 모델 코드에 주입하는 것을 금지한다. 모든 전이 커널 $T_\theta$, 레짐 드리프트 $d_\theta$, 레짐 변조 $m_\theta$, 외곽 링크 $\gamma$는 오직 사실 3-튜플 $(o_t, a_t, o_{t+1})$의 주변 NLL로부터 메타 학습한다.
2. **특권 정보 0:** 학습 스트림은 순수 사실 3-튜플만 허용한다(`privileged_extra = 0`, Pair 0, 참 $z_t$ 0, 평가자 타깃 0).
3. **파라미터 및 수치 정밀도:** 총 메타 파라미터 $\le 3,600$ (예상 `~1,950`: Rev 3.1 $K=1$ EBOF 코어 `1,785` + Rev 4 $K=2$ 잠재-개념 코어 `~165`), 전 구간 `FP64` 결정론적 실행.
4. **Parent-OFF 봉인 및 정확한 `C4a` 게이지 불변성:** 세대 간 전달되는 번들은 유한 고정 크기이며, 부모 파라미터 참조 없이 독립 실행 가능해야 한다. 게이지 변환 $(w_{\text{inline}}, s_{\text{rms}}) \mapsto (\alpha w_{\text{inline}}, |\alpha| s_{\text{rms}})$ ($\alpha = -2.5$)에 대해 최대 예측 차이 $< 10^{-12}$를 필수 메커니즘 게이트로 강제한다.

### 1.2 이중-레짐 통합 구조 ($K=1$ EBOF + $K=2$ Sobolev-RKHS Latent-Concept)

1. **$K=1$ 단일-레짐 분지 (Exact Rev 3.1 EBOF/NIG 보존):**
   - Rev 3.1 `N1_Rev31_EBOF`의 `GRU(2→16)` + `phi_act3(h, a, dw, db)` + 3-스텝 EBOF + 정확한 켤레 NIG BMA(`M0, M1, M2, [M3, M4]`) 및 128-프로브 QR 봉인을 **원형 그대로** 탑재한다.
   - 단, `M0_K1`는 경험 분산 바닥(conjugate NIG 정확 주변우도)을 그대로 사용하여 `W_NULL` Occam 안전성과 W1 초기-$T$ (`T=4, 8`) AUC를 Rev 3.1 수준(`~0.028/0.014/0.021`)으로 보장한다.
2. **$K=2$ 다중-레짐 잠재-개념 분지 (Research 005 돌파 코어):**
   - **외곽 링크:** $g_\theta(u) = (1 - \gamma) u + \gamma \tanh(u)$, $\gamma = \sigma(\alpha_{\text{sat}}) \in (0, 1)$.
   - **전이 커널:** $T_\theta(k \mid j, o_t, a_t)$ — 2층 MLP `Linear(2, 8) → Tanh → Linear(8, 2)`.
   - **레짐 표:** $d_\theta(j, k) \in \mathbb{R}^{2\times 2}$ (초기 대칭 깨짐 `±0.12`), $m_\theta(j, k) \in \mathbb{R}^{2\times 2}$ (초기 `±0.50`).
   - **유계 Sobolev-RKHS 행동 기저 (`D_a = 9`, OOD 외삽 발산 방지):** 비유계 $a^3$를 제거하고 유계 글로벌 원자로 구성:
     $$\Phi_{\text{act}}^{\text{K2}}(a) = \big[1,\; a,\; \tanh(\omega_0 a),\; \tanh(\omega_1 a),\; \tanh^2(\omega_0 a),\; \sin(\omega_2 a),\; \cos(\omega_2 a),\; \sin(\omega_3 a),\; \cos(\omega_3 a)\big]$$
     조→세(Coarse-to-Fine) 2단계 EM(학습 8-스텝, 평가 12-스텝): 전반 절반은 저곡률 원자 `[1, a, tanh(w0*a), tanh^2(w0*a)]` 중심으로 잠재 경로 $z_{0:T}$를 잠금(정리 2 부호-접힘 원천 차단), 후반 절반은 전체 Sobolev 가중 기저로 정밀화.
   - **분산 안장점 차단(정리 1):** $K=2$ E-step/필터링 잡음 스케일 $\sigma_{K2} \in [0.015, 0.045]$ 클램프.
   - **아핀-완비 부모 연산자 대수(정리 3):**
     $$\phi_{\text{op}}^{\text{K2}}(a; p) = \big[1,\; u(a),\; \tanh(2 u(a)),\; u(a)^2,\; u(a) \cdot a\big] \in \mathbb{R}^5$$
   - **부호-대칭 다중 시작점 경쟁(정확한 `C4a` 게이지 불변성):**
     - `Op-only`: `(+0.8 u, -0.8 u, +0.8 u^2 - 0.4, -0.8 u^2 + 0.4)` — $u \mapsto -u$에 대해 정확히 닫혀 있음.
     - `Base / Joint`: `(+0.8 tanh, -0.8 tanh, +0.8 tanh^2 - 0.4, -0.8 tanh^2 + 0.4)` — $u$ 부호와 독립.
     - 각 모형은 사실 지원 HMM 라플라스 주변우도가 가장 높은 승자 분지만 채택(파라미터 공간 `+ / -` 평균 절대 금지).
   - **Parent-OFF 봉인:** 매끄러운 Fourier-Polynomial 기저(`D_c = 17`, 32 가상 프로브 `va = linspace(-1, 1, 32)`)로 최고 근거 모형의 **잠재-분리 불변 연산자 $u_{\text{ep}}(a)$**를 봉인.
   - **폐루프 분석-합성 질의 필터링:** 질의 이력 $Q_{\text{prefix}}$ ($L=4$)에 대해 각 $K=2$ 봉인 모형 $m$을 조건으로 정확 2-상태 전방 필터 $b_4^{(m)}(j) = p(z_4 = j \mid Q_{\text{prefix}}, b^{(m)})$를 계산한 뒤, 예측 공간에서 전체 모형($K=1$ + $K=2$)을 Occam BMA 가중치 $\pi_m$으로 결합한다.
3. **순수 사실 다중 분지 메타 학습 손실:**
   $$\mathcal{L}_{\text{meta}}(\theta) = \mathcal{L}_{\text{BMA}}(Q) + 0.5\, \mathcal{L}_{K=2,\text{active}}(Q) + 0.25\, \mathcal{L}_{K=1,\text{active}}(Q)$$
   평가 시에는 순수 Occam BMA $\pi_{\text{all}}$만 사용한다(보조 손실·오라클 미사용).

---

## 2. 동결 후속 DEV 시드, 비교군 및 단계 게이트 계약

### 2.1 시드 격리 규약 (Strict Contamination Prevention)
- **관측 완료 DEV (절대 신규 평가에 재사용 금지):** `270001..270008` (Rev 2), `272001..272008` (Rev 3.1 W1/W2), `275001..275004` (Research 005 PoC)
- **확인 시드 (절대 접근 금지):** `271001..271024`
- **신규 사전 동결 Rev 4 DEV 시드:** **`DEV_ROOTS_REV4 = [276001, 276002, 276003, 276004, 276005, 276006, 276007, 276008]`** (완전 미관측 8개 루트)
- **Smoke 전용 시드:** `[270001, 270002]` (과학적 주장 금지, 무결성·재개 검증 전용)

### 2.2 비교 암 구성 (7 핵심 암 + 2 기준선 = 9 암, W1 & W2 공통)
1. `Rev4_LCEBOF` (주 평가 모형 — Unified $K=1$ EBOF + $K=2$ Sobolev-RKHS LC-EBOF)
2. `Rev4_LCEBOF_Blocked` (부모 전달 차단 대조군)
3. `Rev4_LCEBOF_K1Only` ($K=2$ 비활성화 절제 — Rev 3.1 EBOF 동등성 및 $K=2$ 기여도 인과 분리)
4. `Rev4_LCEBOF_K2Only` ($K=1$ 비활성화 절제 — 단일 레짐 W1에서의 Occam 전환 가치 분리)
5. `Rev4_LCEBOF_OpenLoop` (질의 시 폐루프 필터링 비활성화, $b_4 = [0.5, 0.5]$ 절제 — 분석-합성 필터링 기여도 분리)
6. `Rev4_LCEBOF_NoSmooth` (조→세 Sobolev 단계 비활성화 절제 — 정리 2 부호-접힘 차단 기여도 분리)
7. `N1_Rev31_EBOF` (동결 Rev 3.1 직접 대조군 — 동일 신규 시드 `276001..276008` 위 헤드-투-헤드 비교)
8. `B006_Delta_NLL` (동결 기준선)
9. `Copy_Init` (동결 기준선)

### 2.3 단계 게이트 및 예산 (사후 기준 완화 절대 금지)

| 단계 | 범위 | 잡 수 및 전이 수 | 통과 게이트 (미달 시 즉시 `HOLD`) |
| :--- | :--- | :---: | :--- |
| **Stage R4-0 (선행 게이트)** | FP64 메커니즘 게이트 + Smoke (`270001..02`, W1/W2/W_NULL) | 36 smoke jobs | ① `C4a` 게이지 오차 `< 1e-12` ② W2 1D 중점 구적법 `G64 vs G128 < 1e-6` ③ W2 하드코딩 0 소스 감사 ④ 파라미터 `<= 3,600` ⑤ 100% clone-resume 비트 일치 ⑥ `Rev4_LCEBOF_K1Only` == Rev 3.1 패리티 |
| **Stage R4-1 (W1 + W2 공동 게이트)** | `W1` & `W2` × `276001..276008` × 9 암 (`80 windows × B=4 × 3 gens × 48 = 46,080/job`) | **144 jobs** (`6,635,520` 전이, Pair 0) | **W1 & W2 모두 완화 없이 평가:**<br>• **W1:** 기존 Rev 3.1 기준(`C1, C3, C4a, C4b, C5` 7/8 승리) 전원 통과 + `Rev4_LCEBOF`가 `N1_Rev31_EBOF` 대비 비열위<br>• **W2:** ① **C1:** 전 세대 `T24 ZeroRatio < 0.50` (8/8 루트에서 Zero 및 B006 우세) ② **C3:** Aligned·Opposite 모두 `>= 6/8` Blocked 우세 ③ **C4a:** `<= 1e-12` (8/8) ④ **C4b:** Related가 `Blocked`, `Structurally-Wrong`, `Sham_OrthRot`, `Copy_Init` 대비 각 `>= 6/8` 승리 (※ `Unrelated`는 기능적 `cos²(f0_rel, f0_unrel)`와 함께 병행 감사 보고; 기준 완화 금지) ⑤ **C5:** `K2_Exact`가 `Blocked`, `K2_from_Blocked`, `ChildSwap_NonGauge`, `K1_Copy` 대비 각 `>= 6/8` 승리 ⑥ **절제 증명:** W2에서 `Rev4_LCEBOF`가 `K1Only` 및 `OpenLoop` 대비 8/8 압도 |
| **Stage R4-2 (확장·전이 게이트)** | `W_IND, W_TABLE, W_NULL` (5 핵심 암) + `C6a [W1↔W2]` + `C6_NovelFreq` (`0` 신규 학습) | 120 jobs (`5,529,600` 전이) | **Stage R4-1 완전 통과 시에만 진입!** `W_NULL` `T24 MSE <= 0.030`, `W_IND / W_TABLE` 3분할(`All / In-Support / OOD`) 정직 보고 |

### 2.4 원시 기록 및 감사 의무
- 모든 잡의 `w80_theta.pt`, `w80_raw.pt`, `complete.json`, `eval_data/`, `COMPUTE_LEDGER_REV4.json`, 및 W2에서 자발적으로 학습된 `(gamma, d_regime, m_regime, flip_probs(a=-0.8, 0, +0.8))` 원시 진단 JSON을 보존한다.
- 모든 `All / In-Support / OOD` 3분할 수치를 의무 보고한다.
- 확인 시드(`271001..271024`)는 Stage R4-2 완료 후 별도 사전 등록 없이는 절대 접근하지 않는다.
