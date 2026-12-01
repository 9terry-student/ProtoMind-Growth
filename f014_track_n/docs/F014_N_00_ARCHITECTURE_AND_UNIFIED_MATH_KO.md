# F014-N-00 — Unified Neural Architecture: NOUS-HFC-N (HFC + LCN + Neural JEPA)

- **연구 ID**: `NOUS-JEPA-FOUNDATION-014 — TRACK N` (독립 DEV, 연구 책임: Antigravity Neon)
- **브랜치**: `research/nous-jepa-f014-neural-hfc` | **시드**: `867001–867999` (5,956개 파일 충돌 `0`, `PASS`)
- **현재 단계**: 실제 PyTorch 7-Arm·Exp A–F 구현 완료, 비기울기 수학·격리·비용 프로브(`P0`, `M0`, `C0`) 완료 | **`optimizer.step = 0` (사용자 승인 대기 중)**

---

## 1. HFC (Rev 2) + LCN (Opus PR003)의 단일 수학 인터페이스 통합

Opus PR003(`2c41a067`, `NOUS-LCN`)의 핵심 수학 원리와 Neon PR002 Rev 2(`932daf1`, `NOUS-HFC`)의 좌표 불변 연합·자율 성장 원리를 **두 개의 독립 모듈을 붙이지 않고 하나의 통합 계산 객체**로 재설계했다.

### 1.1 통합 기능-인식 메시지 (`UnifiedFEM`, `epistemic_kernel.py`)
$$\mathcal{M}_{i \to j} \;=\; \Bigl(\underbrace{\Phi_i(\mathcal{P})}_{\text{좌표 불변 행동 출력 (HFC)}},\;\; \underbrace{(\lambda_i, J_i, h_i)}_{\text{국소 가능도 정보형식 + 계보 (LCN)}},\;\; \underbrace{\mathcal{D}_i}_{\text{지지 인증서}},\;\; \underbrace{\text{role} \in \{\text{BORROWED\_PRIOR},\; \text{OWN\_LIKELIHOOD}\}}_{\text{사전/증거 엄격 분리}}\Bigr)$$
- **이질 좌표·아키텍처 교환**: $d_i \ne d_j$이거나 세포 유형(`neural_repr`, `neural_state`, `neural_bilinear`, `neural_event_latch`)이 다를 때는 $\Phi_i(\mathcal{P})$를 **반드시 `BORROWED_PRIOR`로만** 수신한다(수신 세포의 `own_evidence` 원장에 **증거 가중치 `0`**!). 지지 겹침 + $\tau_0=0$ 주변화 `HSS-KSE-R1` + `HOLD` 반사실 전향 신용 3단계 방벽을 통과할 때만 활성화된다.
- **동일/호환 세포 계보 융합**: 계보 집합 $\lambda_i \cap \lambda_j = \emptyset$일 때만 정보 형식 합($J \leftarrow J + J_i$, $h \leftarrow h + h_i$)을 허용하고, 겹치는 계보는 이중 계수를 즉시 거부한다(`M0-1`: `duplicate_lineage_refused = True`).
- **같은 값 vs 같은 원인 분리 (LCN 명제 5')**: 단일 맥락의 우연한 값 일치는 영구 묶기(`TIE`)를 허용하지 않고 `HOLD`에 두며, 다중 맥락 공변 베이즈 인자(`log_bf_same_cause_vs_coincidence`)로 검증한다(`M0-3`: $C=1$ 거짓 묶기 `96%` $\to$ $C=5$ **`4%`**, 참 재현율 **`100%`**).

### 1.2 신경 JEPA + 이질 학습세포의 양방향 결합 (`neural_jepa.py`, `neural_cells.py`)
1. **Tier-1 인과 순환 신경 JEPA 인코더 ($E_\theta$)**: LayerNorm-GELU MLP + GRU(`CausalNeuralJEPAEncoder`)가 **비선형 워핑 + 부분관측(미관측 속도 $v_t$) 16D 원시 스트림**을 잠재 $z_t \in \mathbb{R}^8$로 사상한다. EMA/stop-grad를 쓰지 않고 **Action-Intervention Excess + C-JEPA Slot Masking + Conditional Innovation VISReg (Epps–Pulley)**에 더해, **인증된 `LIVE` 세포가 보내는 미분 가능 국소 가능도 요청 $\nabla_z \ell_{C_k}(z)$**을 단일 손실로 통합한다(LCN 명제 11 + QJEPA):
   $$\mathcal{L}_{\text{HFC-N}} = \mathcal{L}_{\text{act-pred}} + 0.35\,\mathcal{L}_{\text{act-excess}} + \lambda_{\text{mask}}\mathcal{L}_{\text{C-mask}} + \lambda_{\text{iso}}\mathcal{R}_{\text{innov-VISReg}} + \lambda_{\text{cell}}\sum_{k \in \text{LIVE}} w_k \ell_{C_k}(z_t, a_t)$$
2. **Tier-2 이질 학습세포 (`INITIAL_COMPUTATIONAL_PRIMITIVES` 명시)**:
   - `NeuralReprCell` (비선형 MLP), `NeuralStateCell` (지속 상태 GRU), `NeuralBilinearCell` (회전 불변 저랭크 곱 $(U^\top z)\odot(V^\top z)$), **`NeuralEventLatchCell` (미분 가능 소프트-게이트 $\to$ 어닐링 이산 래치 $g_t = \sigma((v_g^\top z_t - \tau)/T_{\text{temp}})$ — `R2-V1` 회전 래치 병목 및 R013-X `y4` 정면 돌파!)**, `NeuralCompositeSpecialist` (무라벨 부모 출력 결합 + $\phi$-수준 초사전 템플릿).
   - 정직한 범위 표기(지시서 §3): 이 5종 세포 형은 **초기 계산적 선험 구조**이며, Core가 자율 창조하는 것은 세포 인스턴스·신념·묶기·맥락 분화·복합 승격·$\phi$-템플릿이다.
3. **6종 간선 + R1–R6 최소 완화 분산 반증 (`federation_and_falsification.py`)**:
   - HFC의 6종 간선(`E_op`, `E_repr`, `E_prior`, `E_state`, `E_deriv`, `E_comp`) + Vovk–Wang 상관 e-병합 위에 LCN의 **최소 완화 모형 선택(`R1_SCOPE`, `R2_FUNC_ERROR`, `R3_SHARED_REPR`, `R4_BORROWED_CONTAM`, `R5_COMP_EDGE`, `R6_UNTIE_PRINCIPLE`)**을 단일 진단기로 통합했다(`M0-4`: 4종 대표 시나리오 **100% 정확 판별**).
   - 공유 인코더 $E_\theta$가 갱신될 때는 `E_repr` / `R3` 행동 재앵커링 어댑터(`fit_behavioral_reanchor`)로 독립 세포를 무손실 보존하고 영향 받은 세포만 재검증한다.
