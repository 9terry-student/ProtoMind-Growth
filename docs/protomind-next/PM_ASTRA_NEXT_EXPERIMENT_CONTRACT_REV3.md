# PM-ASTRA-NEXT 후속 개발 실험 계약 (Rev 3 — 단일 동결판)

- **문서 ID**: `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV3.md`
- **선행 계약 (무변경 보존)**: `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md` (`5e6d5bf4`) + `PM_ASTRA_NEXT_EVAL_CONTRACT_ADDENDUM_REV2_1_KO.md` (`733c752a`)
- **연구 근거**: `PROTOMIND_NEON_FOUNDATIONAL_RESEARCH_003_KO.md`
- **설계 출처**: `EXTERNAL_RESEARCH_AGENT (Codex Neon)`
- **상태**: `FROZEN_DEV_CONTRACT_REV3` · `DEV NOT_EXECUTED` · `CONFIRMATION NOT_EXECUTED` · `B-008 HOLD` · `N2 HOLD`

> **사후 기준 완화 절대 금지 원칙**: Rev 2·2.1의 **C1(`<= 50%` ALL — In-Support + OOD 통합), C3, C4a, C4b, C5 주 합격 기준은 단 하나도 완화하지 않는다.** 단지 진단의 투명성을 위해 모든 지표에 대해 `All / In-Support / OOD` 3분할 원장을 병기하고, Research 003에서 규명된 초기화·최적화·EBOF 기저 형성 효과를 공정하게 비교한다.

---

## 1. Rev 3 핵심 검증 계약 및 추가 FKC 진단

| 계약 ID | 판정 역할 | 단일 확정 통과 기준 (Rev 2.1 주 기준 100% 유지) |
|---|---|---|
| **C1** | **Phase 1 필수 (주 게이트)** | Pair 손실 `0` 상태에서 **W1·W2**의 `N1_Rev3_MS` / `N1_Rev3_EBOF` 및 해당 `Blocked` 모두 `T=24` held-out 행동 효과 MSE가 `Zero-Contrast` 대비 **`<= 50%` (All 통합 기준 — 완화 없음!)**, 동일 경험 `B006_Delta_NLL` 엄격 상회. *(진단용으로 `In-Support` 및 `OOD` 분할 비율을 원장에 병기한다.)* |
| **C3** | **Phase 1 필수 (주 게이트)** | • W1·W2 **Aligned($s_2=+1$)** 및 **Opposite($s_2=-1$)** 양쪽 모두에서 `Exact < Blocked` (최소 6/8 roots, paired 95% CI 상한 `< 0`).<br>• **W_IND·W_TABLE**: `Exact - Blocked <= +0.005`.<br>• **W_NULL**: `T=24` 행동 MSE `<= 0.030` AND `T=8→16→24` 단조 감소·$\pi(\mathcal{M}_0)$ 단조 증가. |
| **C4a / C4b / C4c** | **Phase 1 필수 (주 게이트)** | • **C4a**: `Equiv-Gauge (-2.5*P)` vs `Related` `|ΔAUC| < 1e-5` (FP32) / `< 1e-12` (FP64).<br>• **C4b (Parent-OFF `g_read=0`)**: W1·W2 모두에서 `Related`가 `Blocked`, `Structurally-Wrong`, `Unrelated`, `Sham` 전원 상회, 균형 Aligned+Opposite에서 `Copy_Init` 상회.<br>• **C4c**: 가상 잔차 MSE, held-out 교사-컴파일 불일치 MSE, $\Psi_{\text{virt}}$ 유효 랭크(`> 1.50` 목표) 보고. |
| **C5** | **Phase 1 필수 (주 게이트)** | 조부모 $\mathcal{O}_1$ 완전 삭제 후 `K3[K2_from_Exact]`가 `K3[Blocked]`, `K3[K2_from_Blocked]`, `K3[ChildSwap_NonGauge]`(자연 학습 $\theta_2+\pi/2$), `K3[Unexperienced_Copy_K1]` 전원 상회 (W1 최소 7/8 roots, W2 최소 6/8 roots 및 paired 평균 우위). `ChildSwap_ScaleGauge_Diag`는 진단 분리 보고. |
| **C6a** | **Phase 1 필수 (전이)** | Donor 학습·동결 $\theta$만 Recipient(`W1→W2`, `W2→W1`, `K0=∅`)에 이전해 `Scratch`, `MAML_Inner3` 대비 초기 AUC 비교. |
| **C6_NovelFreq** | **Phase 1 신규 FKC 핵심 진단** | **기저 형성 vs 계수 추정 분리 판별**: W1($\omega\in[3.2,4.4]$)에서 학습·동결된 `N1_Rev3_MS` (`eb_steps=0`) vs `N1_Rev3_EBOF` (`eb_steps=3` 및 냉시동 `eb_steps=20` 평가 진단)을 **미관측 고주파 세계**(`W_IND` Gen 2, $\omega\in[6.0,7.5]$) 및 **완전 냉시동 W1(`0` 메타훈련)**에 투입해, 온라인 증거 기반 기저 형성의 독립 이득을 정량 측정한다. |

---

## 2. 단일 동결 예산, Arm 매트릭스 및 단계별 실행 게이트 (대안 없음)

### 2.1 단일 동결 훈련 예산 (Rev 2.1과 100% 동일 전이 수!)
- **DEV 시드**: `DEV_ROOTS = [271001..271008]` (8개 독립 root). **확인 시드(`CONFIRM_ROOTS`) 접근 절대 금지.**
- **환경 전이 예산 (전 Arm 동일)**: `N_WINDOWS = 80`, `BATCH_LINEAGES = 4`, `N_GENS = 3`, `T_SUP = 24`, `T_QRY = 24` $\implies$ **Job당 정확히 `46,080` training transitions** (Rev 2.1과 동일!).
- **단일 확정 옵티마이저**: `AdamW(lr = 5e-3, weight_decay = 1e-4)`, `grad_clip = 5.0` *(Rev 2.1 W1에서 `lr=1e-3` × 80스텝의 도달 한계가 입증되었고, `diag05A`에서 동일 80윈도우 `lr=5e-3`가 W1 C1 `0.021/0.081/0.248`을 달성함을 확인함. 비교 공정성을 위해 외부 기준선 `B006_Delta_NLL`·`Copy_Init`·`MAML_Inner3`에도 동일 `lr=5e-3` 또는 기존 `1e-3` 중 발산하지 않는 안정 학습률을 사전 Smoke에서 검증·동결 기록한다 — 단, N1 주 Arm들은 전원 `lr=5e-3` 단일 고정!)*.
- **마일스톤**: `0 / 20 / 40 / 80`, 평가 시점 `STEPS = (4, 8, 12, 16, 24)`, `16 laws/root` (Aligned 8 / Opposite 8) × `32 probes/law` (16 In-Support / 16 OOD).

### 2.2 Rev 3 단계별 게이트 및 Arm 매트릭스 (낭비 방지 staged execution!)
- **Stage R3-0 (필수 CPU FP64 게이트)**: `DCOPLCoreNIG_Rev3_EBOF` (`eb_steps=3`, `1,785` params) + `DCOPLCoreNIG_Rev3_MS` (`eb_steps=0`, `1,783` params)에 대해 `G1–G7`, `G2B`, `G_EBOF_OCCAM` 전원 통과 + 배치-비배치 패리티 `<= 1e-12`.
- **Stage R3-1 (CPU Smoke)**: `SMOKE_ROOTS = [270001, 270002]`, `W1, W2`, `4 windows × batch 2`, 클론 재개 RNG 일치 확인 (과학 결론 금지).
- **Stage R3-2 (Phase 1 W1 게이트 샤드 — 선행 실행)**:
  - **주 비교 Arm (6종)**:
    1. `N1_Rev3_EBOF` (`eb_steps=3`, Parent-OFF 봉인, 다중스케일 잔차 `tanh` + 온라인 NIG 증거 기반 기저 형성)
    2. `N1_Rev3_EBOF_Blocked` (`eb_steps=3`, 부모 차단)
    3. `N1_Rev3_MS` (`eb_steps=0`, 다중스케일 잔차 `tanh`만 적용 — EBOF 온라인 기저 형성의 순수 증분 분리 대조!)
    4. `N1_Rev3_MS_Blocked` (`eb_steps=0`, 부모 차단)
    5. `N1_Rev3_EBOF_Cut` (세대 간 `detach_bundle`, 메타그래디언트 절단 대조)
    6. `N1_Rev3_EBOF_Compositional` (교사 직접 예측 vs 봉인 컴파일 분리 대조)
  - **외부 공정 기준선 (3종, Pair 0)**: `B006_Delta_NLL`, `Copy_Init`, `MAML_Inner3` (Rev 2.1 W1 실패 기록은 그대로 보존·참조).
  - **게이트 조건**: W1 샤드(`8 roots × 9 arms = 72 jobs`)가 C1·C3·C4·C5를 통과(`SUPPORTED_W1_DEV_CANDIDATE`)할 때만 **Stage R3-3 (`W2`, `W_IND`, `W_TABLE`, `W_NULL`, `C6a`, `C6_NovelFreq`)**으로 확장한다. W1이 실패하면 즉시 정지·보존하고 Neon에게 반환한다.
- **보류 유지**: `W3_SHARED_ROT`, `W3_IND_ROT`, `N2_Exact`, `N2_Blocked` (`N2 HOLD_REDESIGN_REQUIRED`), `W4` (역호환 계약 별도 확정 전 보류), `B-008` (`HOLD`).

---

## 3. 공동 판정 및 즉시 반증 규칙 (Zero Ambiguity)
- **`SUPPORTED_DEV_REV3`**: W1 및 W2에서 **All 통합 기준**으로 `C1, C3, C4a, C4b, C5` 전원 충족 + `W_IND`/`W_TABLE`/`W_NULL` 통과 + P17 원장 100% + `Restore` 오차 `< 1e-5` (FP32) / `< 1e-12` (FP64).
- **`FALSIFIED_DEV_REV3`**: Rev 2.1 §4의 5개 즉시 반증 규칙을 100% 그대로 유지한다 (단 하나라도 위반 시 즉시 기각, 기준 완화 금지).
- **독립 확증**: Phase 1 DEV 완료·감사·동결 후 별도 승인 하에 미공개 `CONFIRM_ROOTS` ($\ge 24$)에서 단 1회 실행하며 Holm-Bonferroni 다중성 보정을 적용한다.
