# PM-ASTRA-NEXT 차세대 아키텍처 기술 명세 (Rev 3 — EBOF / DC-OPL-v3)

- **문서 ID**: `PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV3_EBOF.md`
- **선행 명세 (무변경 보존)**: `PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV2.md` (`5e6d5bf4`)
- **이론 근거**: `PROTOMIND_NEON_FOUNDATIONAL_RESEARCH_003_KO.md` (`diag01`~`diag05`)
- **설계 출처**: `EXTERNAL_RESEARCH_AGENT (Codex Neon)`
- **상태**: `SPEC_FROZEN_REV3_EBOF` · `MECHANISM_PASS_REV3_EBOF` · `N2_HOLD_REDESIGN_REQUIRED` · `DEV NOT_EXECUTED`

---

## 1. Rev 2 → Rev 3 핵심 변경점 (단일 동결)

Rev 2의 5-모델 계층적 NIG BMA, 정확 NIG 일관성(`a0 > 1.5`, `lam_eff`, `sse >= 0`), 선형 공분산 전파 Parent-OFF 봉인(`J_c`, `T_comp`), 사영 부호 불변성은 **100% 보존**하며, Research 003에서 규명된 3가지 구조적 한계를 다음 3개 메커니즘으로 해결한다:

| 구성 요소 | Rev 2 (`DCOPLCoreNIG_Rev2`) | Rev 3 (`DCOPLCoreNIG_Rev3_EBOF`) | 해결하는 근본 문제 |
|---|---|---|---|
| **행동/컴파일 기저 구조** | 2층 `tanh(W_act2 @ tanh(W_act1))`, Xavier 초기화(`W_act1_a_rms ≈ 0.62`, 유효 랭크 `1.24`, $\sigma_3=0.008$) | **다중스케일 비붕괴 잔차 `tanh` 기저**: `u1 = tanh(z1)`, `phi_raw = tanh(u1 + W_act2(u1))`, 광대역 등간격 행동 게인(`[0.8..4.5]` / `[0.6..4.8]`, 부호 교대), 바이어스 `[-2.4..2.4]` / `[-2.6..2.6]`, `W_act2 = 0.5 I + 0.08 N(0,1)`, 상태 입력 `0.25x` 축소 (**100% 도메인 무관 `tanh`, `sin` 0**) | 스펙트럼 붕괴 및 99.89% NIG 사전 소거 해소 (유효 랭크 `1.24 → 1.82`, 필요 노름 `19.54 → 0.45`) |
| **초기 NIG 사전정밀도** | `b0=0.05, a_s=0.2, a_b=1.5, a_bt=8.0, a_op=0.5` | `b0=0.01, a_s=0.1, a_b=0.3, a_bt=3.0, a_op=0.2` (여전히 모두 학습 가능 파라미터) | 저잡음 환경에서 고차 비선형 특이모드 과수축 방지 |
| **자율 기저 형성 (신규 핵심 원리)** | 없음 (고정 기저 내 선형 계수 추정만 수행) | **내부 루프 Type-II Empirical Bayes (`K_eb = 3` 스텝)**: 단일 궤적 지원 데이터에서 3/5-모델 계층 NIG BMA 로그 증거 $\mathcal{J}_{\text{evid}}(\Delta w_f, \Delta b_f)$를 미분 가능하게 상승시켜 빠른 원자 변조 `dw_f, db_f` 형성 (`eb_steps=0` 설정 시 순수 `MS-N1` 대조군과 정확 일치!) | Cold-Start / 신규 주파수 영역에서 기저 공간 자체를 경험으로부터 형성 (자동 오컴 벌점 내장) |
| **봉인 번들 (Parent-OFF)** | 5-텐서 `(w_state, w_inline, s_rms, Sigma, sigma2)` | **7-텐서 자기완결 번들**: 기존 5-텐서 + 형성된 빠른 원자 변조 `(dw_c, db_c)` (앞 `d_a` 슬롯에 `dw_f, db_f` 삽입, 나머지 `0`) | 형성된 기저를 부모 포인터 없이 다음 세대로 무손실·닫힌형 승격 |

---

## 2. 수학적 명세 (`DCOPLCoreNIG_Rev3_EBOF`, `1,785` slow params)

### 2.1 차원 및 느린 파라미터 (`1,785`개 $\le 3,600$ 한도 준수)
- `d_h = 16`, `d_s = 6`, `d_a = 12`, `d_op = 4`, `d_c = 20`, `d_total = 22`, `eb_steps = 3` (`N1_Rev3_EBOF`) 또는 `0` (`N1_Rev3_MS` 대조군).
- 기존 Rev 2의 `1,783`개 느린 파라미터에 단 2개 스칼라(`log_eta_eb = log(0.05)`, `log_reg_eb = log(0.05)`) 추가 $\implies$ 총 **`1,785`개**.

### 2.2 중심화 다중스케일 잔차 특징 및 부모 연산자 폐포
- 상태 특징: $\phi_{\text{state}}(h_t) = [1,\, \tanh(W_{\text{state}} h_t)] \in \mathbb{R}^6$.
- 빠른 원자 변조 $(\Delta w_f, \Delta b_f) \in \mathbb{R}^{12} \times \mathbb{R}^{12}$ 하의 중심화 행동 특징:
  $$z_1(h, a; \Delta w_f, \Delta b_f) = W_{\text{act1}}[h; a] + b_{\text{act1}} + a \odot \Delta w_f + \Delta b_f, \qquad u_1 = \tanh(z_1)$$
  $$r_{\text{act}}(h, a) = \tanh\!\big(u_1 + W_{\text{act2}} u_1 + b_{\text{act2}}\big), \qquad \phi_{\text{act}}(h, a) = r_{\text{act}}(h, a) - r_{\text{act}}(h, 0)$$
- 자기완결 컴파일 원자 기저 ($\Delta w_c = [\Delta w_f;\, 0_{8}],\; \Delta b_c = [\Delta b_f;\, 0_{8}] \in \mathbb{R}^{20}$):
  $$\psi_c(h, a; \Delta w_c, \Delta b_c) = \tanh\!\big(W_{\text{comp}}[h; a] + b_{\text{comp}} + a \odot \Delta w_c + \Delta b_c\big) - \tanh\!\big(W_{\text{comp}}[h; 0] + b_{\text{comp}} + \Delta b_c\big)$$
- 부모 연산자 폐포 (`parent_bundle`가 None이면 0):
  $$u(h, a) = \frac{\psi_c(h, a; \Delta w_c^{\text{par}}, \Delta b_c^{\text{par}})^\top w_{\text{inline}}^{\text{par}}}{s_{\text{rms}}^{\text{par}}}, \qquad \tilde{u} = 3\tanh(u/3)$$
  $$\phi_{\text{op}}(h, a) = [\tilde{u},\; \tanh(2\tilde{u}),\; \tilde{u}^2,\; \tilde{u}\cdot a] \in \mathbb{R}^4$$

### 2.3 내부 루프 Type-II Empirical Bayes 기저 형성 (단일 궤적 사실 지원 전용)
지원 궤적 $S = \{(o_t, a_t, y_t)\}_{t=1}^T$에서 초기 $\Delta w_f^{(0)} = 0, \Delta b_f^{(0)} = 0$으로부터 $k = 0, \dots, K_{\text{eb}}-1$ 반복:
1. $\Phi^{(k)} = [\phi_{\text{state}}(h_t),\, \phi_{\text{act}}(h_t, a_t; \Delta w_f^{(k)}, \Delta b_f^{(k)}),\, \phi_{\text{op}}(h_t, a_t)]_{t=1}^T$ 구성.
2. Rev 2와 완전히 동일한 3-모델(`parent=None`: $(1/3,1/3,1/3)$) 또는 5-모델(`parent≠None`: $(1/6,1/3,1/6,1/6,1/6)$) 정확 NIG 주변우도 $\log p(y \mid \mathcal{M}_m, \Phi^{(k)})$ 계산.
3. 계층적 BMA 로그 증거 및 정규화 목적함수:
   $$\mathcal{J}_{\text{evid}}(\Delta w_f, \Delta b_f) = \mathrm{logsumexp}_m\!\big(\log \pi_{0,m} + \log p(y \mid \mathcal{M}_m, \Phi)\big) - \frac{\rho_{\text{eb}}}{2}\!\left(\|\Delta w_f\|_2^2 + \|\Delta b_f\|_2^2\right)$$
   단 $\eta_{\text{eb}} = \exp(\mathrm{clamp}(\text{log\_eta\_eb}, -6, 0))$, $\rho_{\text{eb}} = \exp(\mathrm{clamp}(\text{log\_reg\_eb}, -6, 2))$.
4. 유계 그래디언트 상승 (훈련 시 `create_graph=True`, 평가 시 `create_graph=False`):
   $$\Delta w_f^{(k+1)} = \Delta w_f^{(k)} + \eta_{\text{eb}} \tanh\!\left(\nabla_{\Delta w_f} \mathcal{J}_{\text{evid}}\right), \qquad \Delta b_f^{(k+1)} = \Delta b_f^{(k)} + \eta_{\text{eb}} \tanh\!\left(\nabla_{\Delta b_f} \mathcal{J}_{\text{evid}}\right)$$

> **수학적 불변성 정리**:
> 1. **정확 영-부모 동등성 (`G2`)**: `parent.w_inline = 0`이면 모든 $k$에서 $\phi_{\text{op}} \equiv 0$, 5-모델 BMA 증거가 3-모델 BMA 증거와 **항등적으로 일치**하므로 $\nabla_{\Delta w_f, \Delta b_f} \mathcal{J}_{\text{evid}}$ 역시 항등 일치 $\implies$ `G2 diff < 1e-13` (`diag05B` 실측 **`1.16e-16`**).
> 2. **정확 사영 부호 게이지 불변성 (`G2B`)**: $w_{\text{inline}}^{\text{par}} \to -c\,w_{\text{inline}}^{\text{par}}$, $s_{\text{rms}}^{\text{par}} \to |c|\,s_{\text{rms}}^{\text{par}}$ 시 $\phi_{\text{op}}$의 부호만 반전되므로 각 $\mathcal{M}_m$의 주변우도 및 $\mathcal{J}_{\text{evid}}$가 항등 불변 $\implies$ `G2B w_diff = 2.94e-16`, `pi_diff = 5.55e-16`.

### 2.4 닫힌형 선형 Parent-OFF 봉인 (`8×8 = 64` 카르테시안 프로브)
내부 루프 종료 후 $\Delta w_c = [\Delta w_f^{(K_{\text{eb}})};\, 0_8],\; \Delta b_c = [\Delta b_f^{(K_{\text{eb}})};\, 0_8]$을 고정하고, Rev 2와 동일한 신뢰도 가중 QR 리지 선형 연산자 $J_c$로 `w_inline`, `s_rms`, `Sigma_sealed`, `sigma2_sealed`를 닫힌형으로 계산한다. **질의 예측 NLL은 Rev 2.1과 동일하게 모멘트-정합 가우시안 및 대각 잔차 팽창 예측 근사임을 명시한다.**

---

## 3. 강화 FP64 메커니즘 게이트 (Rev 3 필수 통과 기준)

`diag05_rev3_80win_and_ebof_fp64_gate.py` 검증 실측 기준선:

| 게이트 ID | 검증 범위 (`DCOPLCoreNIG_Rev3_EBOF`, `1,785` params, FP64) | 합격 기준 | `diag05B` 실측 |
|---|---|---|---|
| **G1_AD_FD** | 3세대 전체 (내부 `K_eb=3` Evidence Ascent 통과!) AD vs 중앙차분 FD | `abs < 1e-9, rel < 1e-6` | **`3.17e-11` / `1.49e-7`** |
| **G2_ZERO_PARENT** | `w_inline=0` 부모 vs `Blocked` (`parent=None`) | `< 1e-13` | **`1.16e-16`** |
| **G2B_SIGN_GAUGE** | `P -> -2.5 * P` 시 `w_inline` 및 BMA `pi` 차이 | `< 1e-13` | **`2.94e-16` / `5.55e-16`** |
| **G3_STATE_IMMUT** | 질의 중 빠른 상태 4필드 + `dw_f, db_f` 무변화 | `== 0.0` | `0.0` |
| **G4_SERIAL_ISO** | `io.BytesIO` 직렬화 7-텐서 번들 단독 질의 NLL + 행동효과 | `== 0.0` | **`0.0`** |
| **G5_PD_PSD_EMPTY** | 활성 블록 PD, 전체 PSD, 봉인 PD, 빈 데이터 LML `== 0.0` | `< 1e-14` | PASS |
| **G6_INFO_BOUNDARY** | 미래 세대 교란 시 이전 세대 **7개 봉인 텐서 전체** 누출 | `== 0.0` | **`0.0`** |
| **G7_SPECTRAL_RANK** | 64-프로브 $\Psi_{\text{virt}}$ 유효 랭크 + 교사-컴파일 held-out MSE | `rank > 1.50` *(Rev 2.1 `1.05`에서 강화!)* | **`[1.816, 1.814, 1.816]`** |
| **G_EBOF_OCCAM** | `W_NULL` 24전이에서 내부 증거 상승 시 `MSE <= 0.030` 및 `T=8→16→24` 단조 감소 | `MSE(T24) <= 0.030` | **`0.0180` (`0.180→0.053→0.018`)** |

---

## 4. N2 (`SRPGMCore_Rev2`) 상태: `HOLD_REDESIGN_REQUIRED`
현 신경망 N2는 W1 실패 및 W3 선택 진단(`Exp 3C`) 실패가 확인되었으므로 Rev 3 Phase 1 구현·DEV 범위에서 제외하고 `HOLD`한다.
