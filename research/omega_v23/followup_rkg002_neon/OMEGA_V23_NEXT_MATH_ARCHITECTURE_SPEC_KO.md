# ProtoMind-OMEGA v2.3-RPC — 최종 수학적 아키텍처 명세

- 명칭: **OMEGA v2.3-RPC** (*Reversible Provisional-to-Certified Knowledge-Mediated Architecture with Isolated Prior Knowledge Bus*)
- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 목적: `C3(CKP-EBRD)`의 승격 불능·HOLD 절단 충격(`0.3393 > Replay 0.2423`)과 `B3(RKOA)`의 오지식 무방비(`0/4` 강등)·인과 대조군 누출을 동시에 해결하여, **스스로 형성한 지식을 안전·가역적으로 활용하여 신규 학습 능력을 재귀적으로 발전시키는 구조**를 엄밀히 검증 가능한 형태로 정식화한다.

---

## 1. 핵심 설계 원리 (5대 근본 변경)

### 원리 1. 인식론적 지위와 활용 권한의 3단계 가역적 분리 (`HOLD → PROVISIONAL → CERTIFIED`, `↔ DORMANT → EMPTY`)
기존 `C3`의 치명적 실패(25블록 공적응 HOLD 절단 + `m` 소진으로 LIVE 0건)와 `B3`의 치명적 실패(오지식 영구 잔존)를 해결하기 위해 상태를 **완전히 분리된 3개 인식론적 계층**으로 재설계한다:

1. **`HOLD` — 순수 Shadow 후보 (`w_infer ≡ 0.0`, 부모 자격 없음, 알파 예산 미소모)**
   - **기저 비오염(Zero Co-Adaptation) 원칙**: `HOLD` 슬롯은 추론 및 기저 학습 `L_obs / L_lat`의 `z_next`에 **절대 더해지지 않는다(`w_infer ≡ 0.0`)**!
   - 대신 `HOLD` 전용 손실 $\mathcal{L}_{\text{hold}}$가 `z_next_known.detach() + w_eval * nu_c * dz_c` ($w_{\text{eval}} = 0.50$)로 **다중 시계(h=1, 2) + 교차-레짐 앵커 리플레이**에서 현재 기지 모델(`base + active PROVISIONAL/CERTIFIED`)의 잔차만을 독립 학습한다.
   - **직접 효과**:
     - 미승격 `HOLD`를 회수하거나 프로브 전에 정리해도 기저 모델에 **정확히 `0.0000` NLL 절단 충격**만 발생한다 (Run 1의 `+4.84` 충격 원천 제거!).
     - Phase B 반사실 이득 $\delta_{c,j} = \mathcal{L}_B(\text{known}) - \mathcal{L}_B(\text{known} + w_{\text{eval}}\nu_c\Delta z_c)$가 공적응 허상이 아닌 **순수 외표본 증분 효용**을 측정한다.

2. **`PROVISIONAL` — 가역적 작업 가설 (`L1_PROVISIONAL_REVERSIBLE`, 제한적 활용 + 즉각 강등)**
   - **진입 조건 (`HOLD → PROVISIONAL`)**:
     - `mature_blocks >= 4` ∧ `distinct_episodes >= 2` ∧ 최근 평균 이득 $\bar{\delta}_c > 0.004$ ∧ 에피소드 간 부호 일관성 $\ge 0.70$ ∧ `h=4` 비열화 $\ge -0.015$ ∧ 경험적 신뢰도 $\bar{p}_c \ge 0.62$.
     - *핵심*: `HOLD`에서 내부 파라미터 학습 완료 후 `PROVISIONAL` 진입 즉시 내부 파라미터 동결(`gauge_P`만 가소성 유지), 추론 가중치는 **보수적 상한 $\eta_{\text{prov}} = 0.75$ × 신뢰도 게이트**로 제한 적용:
       $$w_k(s_t) = \eta_{\text{status}} \cdot \nu_k^{\text{dom}}(s_t) \cdot \operatorname{clamp}\!\Big(\frac{\bar{p}_{k,j} - 0.45}{0.30},\; 0.0,\; 1.0\Big), \qquad \eta_{\text{prov}} = 0.75,\; \eta_{\text{cert}} = 1.00$$
   - **오염 차단형 부모 참여**: 신규 `HOLD`는 `PROVISIONAL` 부모의 좌표 $\phi_p$와 벡터장 $\Delta z_p^{\text{dir}}$을 Prior Knowledge Bus를 통해 읽을 수 있으나, **부모의 `creation_id`와 현행 활성 상태에 동적 결속**된다. 만약 `PROVISIONAL` 부모가 반례로 `DORMANT/EMPTY` 강등되면 그 부모로부터의 버스 신호는 **즉시 `0`으로 자동 차단**되어 후속 개념 오염을 방지한다!
   - **즉각적 반례 강등 (`PROVISIONAL / CERTIFIED → DORMANT`)**:
     - 비정상 경험적 신뢰도 $\bar{p}_{k,j} < 0.44$ 또는 단측 CUSUM $S_{k,j}^{\text{neg}} \ge 1.10$ 도달 시 **2~3블록 이내 비파괴 휴면(`DORMANT`, $w_k \equiv 0$)**.
     - 휴면 중에도 수동 그림자 측정으로 반례가 일시적이었음이 확인되면(연속 2블록 양성 이득 ∧ $\bar{p}_k \ge 0.65$) `DORMANT → PROVISIONAL`(또는 원지위) 가역 복귀; 지속 열화 시 `EMPTY` 완전 회수!

3. **`CERTIFIED` — 사후 선택 편향 없는 통계적 인증 지식 (`L1_5_CERTIFIED_EPROCESS`)**
   - **핵심 통계적 돌파구 (Sample-Split Post-Provisional Undiscounted E-Process)**:
     - 후보가 `HOLD → PROVISIONAL`로 승격되어 **가중치가 동결된 직후**에만 인증 순번 $m_{\text{cert}} \ge 1$을 부여하고, **그 이후 새로 도착하는 미관측 Phase B 블록들**에서 $\log E_k = 0$부터 비할인 예측 가능 선형 베팅 e-process를 시작한다!
     - 매 블록 $j$의 leave-one-out 반사실 이득 $\delta_{k,j} = \mathcal{L}_B(\text{without } k) - \mathcal{L}_B(\text{with } k)$에 대해 ($\mathcal{F}_{j-1}$-가측 스케일 $c_{k,j} = \max(0.005, \hat{s}_{k,j-1})$, 유계 이득 $Y_{k,j} = \operatorname{clip}(\delta_{k,j}/c_{k,j}, -1, +1)$, $\mathcal{F}_{j-1}$-가측 베팅률 $\lambda_{k,j} \in [0.30, 0.60]$):
       $$\log E_{k,j} = \log E_{k,j-1} + \log(1 + \lambda_{k,j} Y_{k,j}), \qquad \alpha_{m_{\text{cert}}} = \frac{\alpha_{\text{life}}}{m_{\text{cert}}(m_{\text{cert}} + 1)}, \qquad \tau_{\text{cert}}(m_{\text{cert}}) = \log(1 / \alpha_{m_{\text{cert}}})$$
     - **수학적 엄밀성**:
       1. 선택(HOLD)에 쓰인 데이터와 인증(post-provisional)에 쓰이는 데이터가 **완전 분리(sample-split)**되어 post-selection bias가 `0`이다!
       2. `HOLD` 조기 탈락 후보가 인증 알파 $\alpha_{\text{life}} = 0.05$를 낭비하지 않아, 실제 유효 후보가 $m_{\text{cert}} = 1, 2, 3$ ($\tau = 3.69, 4.79, 5.48$)로 인증에 도달할 수 있다!
       3. `PROVISIONAL`로 이미 활용되며 수명 20~40블록을 자연 확보하므로, 영속적 전역 법칙은 `CERTIFIED`로 승격하고, 일시적/에피소드 랜덤 법칙(`episode_random`)은 `PROVISIONAL` 단계에서 CUSUM으로 강등되어 `CERTIFIED`에 오르지 못한다!
     - **정직한 범위 선언**: 본 e-process는 조건부 유계 이득 귀무가설 $H_0: \mathbb{E}[Y_{k,j}\mid \mathcal{F}_{j-1}] \le 0$ 하의 비할인 슈퍼마팅게일이며, 통계적 인증이 곧 물리 법칙의 진리 증명을 자동 보장하지는 않는다.

---

### 원리 2. 자기 학습(Self Pathway)과 기존 지식 매개 학습(Prior Knowledge Bus $\mathcal{K}_{\text{bus}}$)의 완전 직교 분리 (Phase A1/A2 해결)

기존 v2.3의 A1(무부모 Blocked 부작용)과 A2(`s_aug` 누출)를 구조적 불변식으로 영구 근절한다.

1. **자기 학습 경로 (Self Pathway — 부모 정보 0% 접근)**:
   - 입력을 **오직 원시 기저 상태** $s_t^{\text{raw}} = [z_t;\; m_t;\; a_t] \in \mathbb{R}^{33}$로 엄격 제한한다! (기존 `63D` `s_aug`에서 `phi_live`, `dsum_live` 입력 제거!).
   - 적응형 ARD 병목 $\phi_k \in (-1, 1)^4$:
     $$\tilde{x}_k^{\text{self}} = \sigma(\texttt{m\_in\_logit}_k) \odot s_t^{\text{raw}}, \qquad \phi_k = \sigma(\mathbf{a}_{\phi,k}) \odot \tanh\!\big(W_{\phi,2}^{(k)}\tanh(W_{\phi,1}^{(k)}\tilde{x}_k^{\text{self}} + b_{\phi,1}^{(k)}) + b_{\phi,2}^{(k)}\big)$$
   - 자체 전이 출력: $h_k^{\text{self}} = W_k^{\text{self}}[\phi_k;\; a_t;\; \phi_k \odot a_t;\; \phi_k^{\odot 2}] + b_k^{\text{self}} \in \mathbb{R}^{3}$.
   - **불변식**: `op.m_in_logit, op.ard_logit, op.phi1, op.phi2, op.W_self, op.pi_out`의 학습률은 `acq_mode`에 **절대 의존하지 않는다**!

2. **단일 감사 가능 Prior Knowledge Bus ($\mathcal{K}_{\text{bus}}$ — 부모 정보 100% 집약, 다항식 하드코딩 제거!)**:
   - **고정 68D 다항식 사전 폐기 (Phase B4 반영)**: 임의의 좌표 접기 `(phi_0+phi_2)`와 고정 2차 다항식을 폐기하고, 활성 부모 집합 $\mathcal{P}_c$의 가중 개념 좌표 $\tilde{\Phi}_{\mathcal{P}}(s_t) \in \mathbb{R}^{N_{\text{slot}} \times 4}$로부터 **인간 공식·함수족 가정 없는 순수 쌍선형/비선형 지식 버스**를 구성한다:
     - **(a) 능선 초기화 선형-행동 개념 브리지 (`W_bridge`, 48D)**:
       $$\mathbf{u}_{\mathcal{P}}(s_t, a_t) = [\tilde{\Phi}_{\mathcal{P}}(s_t);\; a_t \cdot \tilde{\Phi}_{\mathcal{P}}(s_t)] \in \mathbb{R}^{48}, \qquad h_c^{\text{bridge}} = W_c^{\text{bridge}}\,\mathbf{u}_{\mathcal{P}}$$
       스폰 시 활성 부모가 존재하고 `acq_mode != 'blocked'`이면 시드 잔차 $Y_{\text{seed}} = E_{\text{seed}}\Pi_c^{\text{out}(0)}$에 대해 닫힌 형식 능선 회귀 $W_c^{\text{bridge}(0)} = ((U^\top U + \lambda I)^{-1} U^\top Y_{\text{seed}})^\top$로 즉시 초기화! (비활성 부모 열은 정확히 `0` → 저분산·고일반화).
     - **(b) SVD-초기화 비선형 합성 인코더 (`f_comp`)**:
       $$h_c^{\text{comp}} = W_{c2}\tanh(W_{c1}[\tilde{\Phi}_{\mathcal{P}}(s_t);\; a_t] + b_{c1}) + b_{c2} \in \mathbb{R}^3$$
       임의의 비다항/임계값/삼각/에너지 결합 법칙을 자율 합성한다. 스폰 시 `W_{c1}`의 앞쪽 행들을 활성 부모 시드 행렬의 상위 우특이벡터(SVD)로 정렬 초기화하여 탐색 공간을 축소한다!
     - **(c) Depth-1 비공선성 Lie-차분 연산자 호출**:
       $$\delta z_c(t) = 0.25\,\Pi_c^{\text{out}}\tanh(W_{\text{shift}}^{(c)}[\phi_c;\; a_t] + b_{\text{shift}}^{(c)}), \qquad \Delta z_c^{\text{call}}(t) = \sum_{p \in \mathcal{P}_c} \beta_{c,p}\Big[\Delta z_p^{\text{dir}}(s_t^{\text{raw}} + [\delta z_c;\mathbf{0}], a_t) - \Delta z_p^{\text{dir}}(s_t^{\text{raw}}, a_t)\Big]$$
       **엄격한 Depth-1(`dz_p^dir`만 호출)**으로 지수 연산 폭발(`1,337s`)을 완전 제거하면서 기존 연산자 벡터장의 미분/결합 재사용을 보존한다!
     - **(d) 가역적 직교 보호 $P_{\mathcal{B}}(s_t)$ 및 부모-조건부 메타 가소성 $\alpha_{\text{prior}}$**:
       - `alpha_prior` 승수는 **오직 활성 부모가 1개 이상 존재하고(`len(callable_parents) > 0`) `acq_mode != 'blocked'`일 때**, 그리고 **오직 Prior Knowledge Bus 파라미터(`W_bridge, comp1/2, shift, beta_call`)에만** 적용된다!
       - **수학적 무부모 No-Op 정리 (A1 완벽 해결)**:
         $$|\mathcal{P}_c| = 0 \implies \mathcal{K}_{\text{bus}} \equiv \mathbf{0},\; P_{\mathcal{B}} \equiv I,\; \alpha_{\text{prior}} \text{ 미적용} \implies \theta_{\text{Normal}} \equiv \theta_{\text{Blocked}} \equiv \theta_{\text{Sham}} \text{ (비트 단위 차이 } 0.0\text{!)}$$

---

### 원리 3. 정보 파괴 검증형 용량 일치 Sham 및 완전 추적 P17-RKG 개입 (Phase A3 해결)

1. **비동기 시간 순열(Asynchronous Cross-Step Derangement) Sham**:
   - 기존 고정 직교 회전(`R^2 = 1.000` 정보 누출!)을 완전 폐기한다.
   - `acq_mode == 'sham'`에서는 활성 부모의 실제 추론 출력은 **100% 정상 유지**하되, 신규 `HOLD`의 Prior Knowledge Bus $\mathcal{K}_{\text{bus}}$로 들어가는 부모 좌표 $\tilde{\Phi}_{\mathcal{P}}(s_t)$와 Lie 호출 부모 차분 $\Delta z_p^{\text{dir}}(s+\delta z) - \Delta z_p^{\text{dir}}(s)$을 **동일 분포·동일 노름·동일 랭크·동일 파라미터/FLOPs를 유지하되 현재 상태 $s_t$와 시간적으로 비동기 순열(deterministic derangement over rolling trajectory bank, 시차 $\ge 5$ 스텝 + 독립 부호 플립)**된 Sham 텐서로 대체한다!
   - `P_B` 보호 부분공간도 동일 랭크(`R_out=3`)의 무작위 정규직교 기저 $Q_m^{\text{sham}}$으로 대체한다.
   - **기계적 검증 의무**: 선형 및 능선 회귀 test $R^2$가 Normal `~1.0` 대비 Sham `~0.0` (`< 0.15`)로 정보 파괴됨을 매 검증 스위트에서 자동 확인한다!

2. **완전 A/B Trajectory SHA-256 Digest & Creation-ID 경계**:
   - P17-RKG 프로브의 모든 모드(`Normal, Acq_Blocked, InfoDestroyed_Sham, Corrupted_Knowledge, Restored_Knowledge`)는 매 블록 Phase A 전체(16스텝) + Phase B 전체(16스텝)의 `(obs_vecs, obs_ints, acts, clock, episode)` 전체 시퀀스를 SHA-256으로 대조하여 **완전한 쌍대 경험 동일성**을 강제 검증한다.
   - 프로브 시작 시점의 기존 지식 부모들은 불변 `creation_id` 집합 `probe_anchor_parent_cids`로 고정 기록되며, `Acq_Blocked`는 이 부모들의 추론(`b0 NLL` 차이 `== 0.0`)을 100% 보존하면서 신규 `HOLD`로의 버스만 차단한다.
   - `Restored_Knowledge`는 블록 `1..4` 동안 `Acq_Blocked`와 비트 단위 동일(`max|Δθ| == 0.0` 검증!)하게 학습한 뒤, 블록 `4` 경계에서 정확히 Prior Knowledge Bus를 재연결하고 블록 `5..8`의 가역적 학습 회복을 측정한다.

---

### 원리 4. 도메인 커널 및 `L_inner` 앵커 리플레이 유지 + 균형 다단계 평가 (Phase A4 해결)
- Run 1 `coupled_e3 root 51002`에서 검증된 **`L_inner` 레짐-층화 앵커 리플레이** (`ΔB48→B64 = +0.023~+0.074`, v2.2의 `+1.85~+2.52` 붕괴 완치) 및 **이중-공간 Dead-Zone 도메인 커널** $\nu_k^{\text{dom}}$을 계승하되, `nu_dom`의 입력 4D를 순수 원시 상태 `s_raw` 상위 4개 인덱스로 지정하여 부모 없는/있는 슬롯 모두 안정화한다.
- **`rkg_3stage_curriculum` 무편향 다단계 평가**: 초기 `clock=0`(Stage 1)만 평가하던 편향을 제거하고, Stage 1(`coupled_e1`형), Stage 2(펄스-보존), Stage 3(`coupled_e3`)을 각각 독립 평가하고 균형 평균을 별도 보고한다.
- **`C0_Replay_Monolithic` 공정 대조군**: 기존 `C0`에서 리플레이를 꺼서 발생한 교란(`0.8317`)을 제거하여, `C0_Replay_Monolithic`도 동일한 `L_inner` 층화 앵커 리플레이를 포함하되 연산자 슬롯만 0개인 진정한 동등 예산 단일망 대조군으로 구성한다.

---

## 2. 상태 전이 및 연산 비용 요약

| 상태 | 추론 가중치 $w_k$ | 부모 버스 참여 | 파라미터 가소성 | 승격/강등 조건 |
|---|---|---|---|---|
| `HOLD` (Shadow) | **`0.0` (완전 격리)** | 불가 | 전체 가소적 (`L_hold`) | 4블록+2에피소드+`cred>=0.62`+`gain>0.004` → `PROVISIONAL`; 10블록 정체 → `EMPTY` |
| `PROVISIONAL` | `0.75 * nu * g(cred)` | 가능 (동적 결속) | 내부 동결 (`gauge_P`만) | 사후 e-process $\log E \ge \tau(m_{\text{cert}})$ → `CERTIFIED`; `cred<0.44` or `CUSUM>=1.1` → `DORMANT` |
| `CERTIFIED` | `1.00 * nu * g(cred)` | 가능 (최우선 보호) | 내부 동결 (`gauge_P`만) | `cred<0.42` or `CUSUM>=1.2` → `DORMANT` (영구 반증 가능!) |
| `DORMANT` | **`0.0` (비파괴 침묵)** | **즉시 `0` 차단** | 완전 동결 | 연속 2블록 양성 ∧ `cred>=0.65` → 원지위 복귀; 8블록 지속 열화 → `EMPTY` |
