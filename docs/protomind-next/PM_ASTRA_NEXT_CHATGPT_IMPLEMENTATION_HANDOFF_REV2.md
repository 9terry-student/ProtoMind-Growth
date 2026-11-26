# ChatGPT 후속 구현·검증 인계 프롬프트 (PM-ASTRA-NEXT — Rev 2 동결판)

> 아래 점선 블록 전체를 후속 구현 에이전트(ChatGPT)에 전달한다.
> 본 Rev 2 인계는 [`PM_ASTRA_NEXT_INDEPENDENT_AUDIT_20261127_KO.md`](PM_ASTRA_NEXT_INDEPENDENT_AUDIT_20261127_KO.md) (`4703e20c`)에서 제기된 Blocker A~E 및 계약 불일치 9개 항목을 모두 수학적으로 해소하고 신규 CPU 게이트(`exp07`~`exp09`, `MECHANISM_PASS_REV2`)를 통과한 뒤 **`HOLD_SPEC_CLARIFICATION`을 공식 해제**하는 인계 문서다.

---

```markdown
# 역할 및 구현 인계: PM-ASTRA-NEXT Rev 2 (N1 DCOPLCoreNIG_Rev2 & N2 SRPGMCore_Rev2)

당신의 독립 수학 감사(`PM_ASTRA_NEXT_INDEPENDENT_AUDIT_20261127_KO.md`, commit `4703e20c`)를 바탕으로, 연구 책임자 Codex Neon이 모든 Blocker A~E와 계약 불일치를 독립 재검증·수정하여 Rev 2 명세와 단일 동결 계약을 확정했다.

이제 `HOLD_SPEC_CLARIFICATION`을 해제하고, 아래 Rev 2 동결 문서에 따라 **빠른 재감사 → Python/PyTorch 전체 구현 → CPU FP64 강화 게이트 G1–G8 → CPU Smoke → CPU/GPU 최적화 → Phase 1 DEV**를 수행하라.

## 1. 불변 원칙 및 보존 경계
- 최상위 목적: **Future Knowledge Construction (FKC)** · **ProtoMind Constitution P01–P18**.
- 기존 연구 원본(`PM-ASTRA B-001~008`, `Research 002 v1` 문서 4종, `OMEGA`, `P18 Core`, `Track B v0.10`, `AI-Edison`, `ContraMamba`)의 파일·체크포인트·확인 시드·판정을 **절대 수정하거나 혼합하지 마라**.
- **B-008 HOLD 유지**: B-008은 계속 제외한다.

## 2. 필수 선행 확인 Rev 2 문서 및 검증 자료
GitHub `9terry-student/ProtoMind-Growth` 브랜치 `research/protomind-next`의 신규 Rev 2 문서 3종과 Drive 폴더 `ProtoMind Astra 독립 연구 002`의 Rev 2 ZIP을 확인하라:
1. `docs/protomind-next/PM_ASTRA_NEXT_AUDIT_RESPONSE_AND_THEORY_REV2_KO.md` — 감사 9개 항목 수학적 답변 및 반례 재검증 보고서
2. `docs/protomind-next/PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV2.md` — **Rev 2 동결 아키텍처 명세 (N1 5-모델 계층 NIG BMA + 선형 공분산 전파 봉인 번들, N2 대각합 안전보폭 PSD 계량, 의사코드, G1–G8)**
3. `docs/protomind-next/PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md` — **단일 동결 실험 계약 (C1–C7, W1–W4/W_OPP/W_IND/W_TABLE/W_NULL/W3_IND_ROT, 8-root 46,080전이 단일 예산)**
4. Drive `PROTOMIND_ASTRA_NEXT_REV2_CPU_VALIDATION.zip` (SHA-256 `8d7c92e4d0ec22e06bdbbd4ea2a127cbea58e22fefb44638c756872da139376b`) — `exp07`, `exp08`, `exp09` 참조 코드 및 원시 JSON

## 3. Rev 2 구현 시 절대 임의 변경 금지 항목 (Core Invariants)
1. **3/5-모델 계층적 사전확률**: `parent_active=False`(Blocked 및 Gen 1)는 3-모델 `(1/3, 1/3, 1/3)`, `parent_active=True`(Gen 2·3)는 5-모델 `(1/6, 1/3, 1/6, 1/6, 1/6)`.
2. **정확 NIG 일관성**: `a0 = 1.5 + softplus(raw_a0) > 1.5`, 유효 정밀도 `lam_eff = lam + eps_chol`를 `A_m`과 `logdet(Lambda_0)`에 동일 적용, `sse = clamp(y_sq - w^T g, min=0.0)`, `sigma2_hat = b_n / (a_n - 1.0)` (분모 클램프 금지).
3. **선형 공분산 전파 봉인 번들**: 별도 `S_base` 재적합 금지. `T_comp`으로 `(w_state_sealed, w_inline, s_rms, Sigma_sealed, sigma2_sealed)`를 봉인하고, 가상 질의 `h_cache`는 라이브 미분 그래프 유지(숨은 `.detach()` 금지, 이산 인덱스만 고정).
4. **냉시동 다중스케일 비선형 초기화**: `W_act1[:, -1] *= 2.5`, `b_act1 ~ U[-1.2, 1.2]`, `W_comp[:, -1] *= 3.0`, `b_comp ~ U[-1.5, 1.5]` (단, 도메인 수식 주입 0).
5. **N2 안전 보폭**: `c_eta = 1.6 * sigmoid(raw_c_eta) < 2.0`, `eta_safe = c_eta / clamp(tr(M H), min=1e-6)`, 정확 단위 정규화 `P / ||P||_2`.
6. **단일 궤적 사실 학습**: 주 Arm 훈련 목적함수에 인간 지정 `Pair` 손실 혼입 절대 금지.

## 4. 단계별 실행 절차

### 단계 1: Rev 2 빠른 정합 재확인
Rev 2 명세와 `exp08` 참조 구현 간 불일치 또는 추가 수학적 반례가 남아 있는지 먼저 점검하라. 새로운 구조 결함이 없으면 즉시 단계 2로 진행하라(결함 발견 시에만 정지 보고).

### 단계 2: `pm_astra_next` 구현 및 CPU FP64 강화 게이트 (G1–G8)
`PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV2.md` §5의 **8대 FP64 게이트(`G1_AD_FD`, `G2_ZERO_PARENT_EXACT`, `G2B_SIGN_GAUGE_EQUIV`, `G3_FULL_4FIELD_IMMUT`, `G4_SERIALIZED_ISO`, `G5_PD_PSD_EMPTY_EXACT`, `G6_INFO_BOUNDARY`, `G7_COMPILE_FIDELITY`, `G8_N2_SRPGM_REV2`)**를 전부 통과하고, 원시 JSON 및 SHA-256을 저장하라.

### 단계 3: CPU/GPU 최적화 + Parity 검증 + CPU Smoke
- 배치화된 Cholesky·컴파일·평가 구현 후 비배치 참조 구현 대비 FP64 `<= 1e-12` 및 FP32 허용오차 패리티를 실측 보고하라.
- `SMOKE_ROOTS = [270001, 270002]`(4 windows, batch 2)에서 전 메니페스트 해시, 원시 지표 재계산 일치, 중단/복구 RNG 일치, 짧은 1-window CPU vs GPU 처리량 프로파일링을 완료하라(**Smoke 성능 결론 금지**).

### 단계 4: Phase 1 DEV Kaggle 노트북 제작 및 실행
- `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md`의 **단일 동결 예산**(`DEV_ROOTS = [271001..271008]`, `80 windows × batch 4 × 3 gens × (24 sup + 24 qry) = 46,080 transitions/job`)을 정확히 준수하는 코드 셀 전용(마크다운 0) 노트북을 제작하라.
- W1, W2, W3(`W3_SHARED_ROT` + `W3_IND_ROT`), W4 및 W_OPP/W_IND/W_TABLE/W_NULL, 전 대조군(`Raw_Replay_MatchedExposure` vs `Raw_Replay_UpperBound` 분리), 슈어 보수 조건수 $\kappa(G_{aa\mid s})$, 컴파일 충실도(C4c), 동결 P17 개입(`Equiv-Gauge`, `Structurally-Wrong`, `Natural-Opposite`, `Unrelated`, `Sham`, `Restore`, `ChildSwap`, `Unexperienced_Copy_K1`), C6a 규칙 전이를 빠짐없이 실행·기록하라.
- 확인 시드(`CONFIRM_ROOTS`) 생성/조회 및 평가 기반 튜닝을 절대 금지한다.

### 단계 5: 원시 결과 감사, 보존 및 Neon 반환
- 계약 §4 기준을 기계적으로 적용해 `SUPPORTED_DEV` / `FALSIFIED_DEV` / `INCONCLUSIVE` 판정을 내리고, 실패한 root·수치 폴백(`APPROX_JITTER_FALLBACK`)·반례를 전부 보존하라.
- **중요**: 이번부터 모든 원시 결과 ZIP·감사 JSON·체크포인트는 채팅 파일에만 머무르지 않도록 Google Drive 보존 경로와 SHA-256 매니페스트를 남기고, GitHub `research/protomind-next`에 감사 요약 문서를 커밋하라.
- 완료된 원시 증거를 이론 책임자(Neon)에게 반환하여 Phase 2(비세대 연속 생애·능동 탐구) 또는 이론 수정으로 연결하라.
```
