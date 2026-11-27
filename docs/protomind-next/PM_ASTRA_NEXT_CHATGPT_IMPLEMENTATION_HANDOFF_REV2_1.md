# ChatGPT 최종 구현 인계 지시서 (PM-ASTRA-NEXT — Rev 2 + Rev 2.1 보완판)

> 아래 점선 블록 전체를 후속 구현 에이전트(ChatGPT)에 전달한다.
> 본 지시는 [`PM_ASTRA_NEXT_REV2_INDEPENDENT_AUDIT_20261127_KO.md`](PM_ASTRA_NEXT_REV2_INDEPENDENT_AUDIT_20261127_KO.md) (`01df0c02`)의 R2-A~R2-E 지적을 [`PM_ASTRA_NEXT_EVAL_CONTRACT_ADDENDUM_REV2_1_KO.md`](PM_ASTRA_NEXT_EVAL_CONTRACT_ADDENDUM_REV2_1_KO.md)와 `exp10` CPU 검증(`MECHANISM_PASS_REV2_1`)으로 모두 동결한 뒤, **`HOLD_EVAL_CONTRACT`를 최종 해제하고 전체 구현 및 Phase 1 DEV로 진입**하도록 하는 최종 인계 문서다.

---

```markdown
# 최종 구현 인계: PM-ASTRA-NEXT (Rev 2 기술 명세 + Rev 2.1 평가 계약 보완)

당신의 Rev 2 독립 감사(`PM_ASTRA_NEXT_REV2_INDEPENDENT_AUDIT_20261127_KO.md`, commit `01df0c02`)에서 제기된 R2-A~R2-E 평가 계약 및 게이트 범위 항목을 연구 책임자 Codex Neon이 독립 검증(`exp10`, 4/4 통과)하고 Rev 2.1 Addendum으로 최종 동결했다.

N1(`DCOPLCoreNIG_Rev2`)과 N2(`SRPGMCore_Rev2`)의 핵심 수학 원리는 변경되지 않았다. 이제 `HOLD_EVAL_CONTRACT`를 최종 해제한다. 아래 동결 문서 세트를 결합 기준으로 삼아 **`pm_astra_next` 전체 신경망 구현 → 전체 규모 CPU FP64 게이트(G1–G8) → CPU Smoke → Phase 1 DEV Kaggle 노트북 제작 및 실행**을 진행하라.

## 1. 불변 원칙 및 단일 기준 문서 세트
- **최상위 목적**: Future Knowledge Construction (FKC) · ProtoMind Constitution P01–P18 (변경 금지).
- **보존 경계**: 기존 연구 원본(`PM-ASTRA B-001~008`, `Research 002 v1`, `OMEGA`, `P18 Core`, `Track B v0.10`, `AI-Edison`, `ContraMamba`)의 파일·체크포인트·확인 시드·판정을 절대 수정·혼합하지 마라. `B-008 HOLD` 유지.
- **결합 기준 문서 (GitHub `9terry-student/ProtoMind-Growth`, branch `research/protomind-next`)**:
  1. **아키텍처 기준**: `docs/protomind-next/PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV2.md`
  2. **기본 실험 계약**: `docs/protomind-next/PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md`
  3. **최종 평가 계약 보완 (R2-A~R2-E 우선 적용)**: `docs/protomind-next/PM_ASTRA_NEXT_EVAL_CONTRACT_ADDENDUM_REV2_1_KO.md`
  4. **최소 CPU 검증 참조 번들**: Drive `Rev2_1_Eval_Contract_Addendum/PROTOMIND_ASTRA_NEXT_REV2_1_CPU_VALIDATION.zip` (`exp10_rev21_eval_contract_validation.py`, SHA-256 `826342a4f6798c9562fcedeee92e94074e730d4b1afe8502774fd355f904e183`)

## 2. Rev 2.1에서 최종 확정·우선 적용할 5대 계약 조항 (임의 변경 금지)
1. **R2-A (W2 C1 주 평가 대상)**:
   - W2의 C1/C3/C4/C5 행동 효과 MSE 및 AUC는 **관측 이력 조건부 기대 행동효과 $\Delta_{\text{obs}}^*(h_{1:4}; a, a')$**를 주 정답으로 채점한다 (`EVALUATOR_ONLY`, $N_p=2,048$ Rao-Blackwellized Particle Filter + 미래 코인 $u_{\text{flip}}$ 해석 적분, 2-시드 MC RMS `< 5e-4` 확인).
   - C1 통과 기준은 `MSE(Δ_hat, Δ_obs*) <= 0.50 * E[(Δ_obs*)^2]` ($R_{\text{obs}}^2 \ge 0.50$) 및 동일 경험 `B006_Delta_NLL` 엄격 상회로 유지한다.
   - 2차 진단으로 실현 포크 MSE, 비가역 하한($B_{\text{PO}} + B_{\text{aleat}}$), 초과 위험을 원장에 병기한다.
2. **R2-B (C5 Child-Swap 자연 학습 비게이지 형제)**:
   - W1 Gen 2: $h_2(a) = b_1 \tanh(2 h_1(a)) + b_2 \cdot 2(h_1(a)^2 - 0.5)$, W2 Gen 2: $f_2(a) = b_1 f_1(a) + b_2 \cdot 2(f_1(a)^2 - 0.5)$, $(b_1,b_2)=s_2 r_2(\cos\theta_2,\sin\theta_2)$, $s_2\in\{\pm 1\}$(50:50 Aligned/Opposite), $r_2\sim U[0.75,1.25]$, $\theta_2\in\{\pi/6,\pi/3\}$.
   - **`K3[ChildSwap_NonGauge]`** (C5 필수 주 음성 대조): 동일 조부모 아래 $\theta_2^{\text{swap}}=\theta_2+\pi/2 \implies (-b_2,+b_1)$ 법칙에서 **실제 경험 $T_{\text{sup}}=24$로 자연 학습·봉인된 형제**를 사용한다. **오라클 함수 대체 절대 금지.**
   - **`K3[ChildSwap_ScaleGauge_Diag]`** ($-1.4(b_1,b_2)$ 자연 학습): 게이지 동치 진단 대조군으로 분리 보고(Pass/Fail 음성 대조에서 제외).
3. **R2-C (W3 단일 예산·마일스톤·Haar $SO(6)$)**:
   - W3 훈련: `120 windows × batch 4 × 2 gens × (24 sup + 24 qry) = 46,080 transitions/job`, 마일스톤 `0 / 30 / 60 / 120`, 평가 시 Gen 2 스냅샷 $t \in \{4, 8, 12, 16, 24\}$ (`t=8` 소표본 스냅샷 + AUC 주 보고).
   - `W3_IND_ROT`은 Mezzadri QR 부호 교정 Haar $SO(6)$ ($\det=+1$)로 추출한다. `exp07` `88×`는 해석적 증인이며 DEV 성능 주장이 아님을 유지한다.
4. **R2-D (무조건 분리 `W_IND` & N2 정의역)**:
   - `W_IND`: $\omega_1 \sim U[2.0, 3.5]$ (Gen 1 $\sin$) $\perp$ $\omega_2 \sim U[6.0, 7.5], \phi\sim U[0,2\pi)$ (Gen 2 $\cos$). 조건부 절단 사용 금지.
   - N2 사영 불변성 정의역은 활성 비영 노름 $\|P\|_2 > \tau_{\text{zero}} = 10^{-12}$로 문서화·검증한다.
5. **R2-E (전체 규모 FP64 구현 게이트 및 예측 근사 공시)**:
   - 구현 완료 후 반드시 **실제 DEV 규모**에서 G1–G8을 통과하라:
     - N1(`1,783` params, `8×8=64` 카르테시안 프로브): `G1` (`<1e-9`), `G2`, `G2B`, `G3`, `G4` (NLL+행동효과 모두 `0.0`), `G5`, `G6` (봉인 번들 5개 텐서 전체 누출 `0.0`), `G7` (`psi_eff_rank > 1.05` + PyTorch held-out 교사-컴파일 불일치 MSE).
     - N2(전 신경망 `GRU + W_state + centered phi_f + PSD metric + NLL head`, `1,709` params): `G8` (3세대 AD vs FD `<1e-9`, 내부 손실 단조 감소, 활성 정의역 `||P|| > 1e-6` 사영 게이지 오차 `<1e-13`).
   - NIG 결합 사후분포의 정확성과 질의 NLL 헤드의 **모멘트-정합 가우시안 / 대각 잔차 팽창 예측 근사**를 코드·보고서에 명시적으로 구분하라.

## 3. 실행 순서 및 산출물 반환 규약
1. **구현 및 전체 규모 FP64 G1–G8 통과**: `pm_astra_next` 패키지 구현 후 G1–G8 원시 JSON + SHA-256 저장. (신규 구조 결함이 없는 한 기초 이론 재감사 반복 불필요.)
2. **배치 최적화 + 패리티 + CPU Smoke**: `SMOKE_ROOTS = [270001, 270002]` (`4 windows × batch 2`), 비배치 대비 FP64 `<= 1e-12` 패리티, 원시 지표 재계산 일치, 중단/복구 RNG 일치 확인 (**Smoke 과학 결론 금지**).
3. **Phase 1 DEV Kaggle 노트북 제작 및 실행**: 코드 셀 전용(마크다운 0), `DEV_ROOTS = [271001..271008]`, 전 환경(`W1, W2, W3_SHARED_ROT, W3_IND_ROT, W4, W_OPP, W_IND, W_TABLE, W_NULL`) 및 전 대조군·P17 개입·C6a 실행. **확인 시드(`CONFIRM_ROOTS`) 접근 절대 금지.**
4. **보존 및 반환**: 원시 결과 ZIP·매니페스트·체크포인트를 Google Drive에 보존(SHA-256 readback 포함)하고, GitHub `research/protomind-next`에 DEV 감사 요약 보고서를 커밋한 뒤 Neon에게 반환하라.
```
