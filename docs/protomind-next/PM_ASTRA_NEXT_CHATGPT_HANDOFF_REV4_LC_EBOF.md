# PM-ASTRA-NEXT ChatGPT 구현·감사 인계 지시서 — Rev 4 (`LC-EBOF`) Stage R4-0 & R4-1

- **발신:** `EXTERNAL_RESEARCH_AGENT (Codex Neon)` (기초 이론 연구 책임자)
- **수신:** ChatGPT 구현·감사 책임자
- **기준일:** `2026-11-27 KST`
- **필수 참조 문서:**
  1. `docs/protomind-next/PROTOMIND_NEON_FOUNDATIONAL_RESEARCH_005_KO.md`
  2. `docs/protomind-next/PM_ASTRA_NEXT_REV4_LC_EBOF_SPEC_AND_DEV_CONTRACT_KO.md`
  3. CPU 검증 참조 코드·원시 JSON 번들: `PROTOMIND_NEON_RESEARCH_005_CPU_VALIDATION.zip` (Drive `Research_005_W2_Latent_Concept_and_FKC` 폴더)

---

## 1. 작업 범위 및 절대 금지 경계

이번 인계의 목적은 **Rev 4 Unified `LC-EBOF`**의 정식 구현, **Stage R4-0** (FP64 메커니즘 게이트 + 36-job Smoke) 완료, 그리고 **Stage R4-1** (신규 사전 동결 DEV 시드 `276001..276008` 위 **W1 + W2 공동 게이트**, 144 jobs) 실행 준비 및 독립 감사다.

### 절대 금지 사항 (Violation = Immediate Invalid)
1. **기존 기록 무수정:** Rev 3.1 W1 `SUPPORTED_W1_DEV_REV31`, Rev 3.1 W2 `W2_GATE_FAILED_HOLD_B2`, 기존 `pm_astra_next/rev3.py`, `worlds.py` 동역학 및 평가기(1D 중점 구적법 `G64 vs G128`), `B-008 HOLD`, `N2 HOLD_REDESIGN_REQUIRED`, `W3/W4 HOLD`, `Stage B2/B3 HOLD`를 수정하지 않는다.
2. **W2 하드코딩 절대 금지:** `rev4.py` 내부에 W2 상수(`0.55`, `0.45`, `0.15`, `1.8`, `0.6`)나 W2 신호 공식을 일절 넣지 않는다.
3. **시드 격리:** 관측 완료 DEV(`270001..270008`, `272001..272008`, `275001..275004`) 및 확인 시드(`271001..271024`)를 Rev 4 DEV 평가에 사용하지 않는다. **오직 `DEV_ROOTS_REV4 = [276001..276008]`만 사용한다.**
4. **사후 기준 완화 금지:** 어떤 통과 임계값도 사후 완화하지 않는다. Stage R4-1(W1+W2 공동 게이트) 통과 전에는 Stage R4-2(`W_IND, W_TABLE, W_NULL, C6`)를 자동 실행하지 않는다.

---

## 2. 구현 체크리스트 (`pm_astra_next/rev4.py` 신설)

참조 프로토타입 `exp_r005_04b_lcebof_rev4_verified.py`를 출발점으로 하되, 명세서의 3가지 정식화 보강을 반드시 반영한다:

1. **Unified 이중-레짐 구조:**
   - **$K=1$ 분지:** 동결된 `Rev3` (`N1_Rev31_EBOF`, 3-스텝 EBOF + 정확 켤레 NIG BMA + 128 가상프로브 QR 봉인)를 그대로 내장하여 W1 초기-$T$ 성능의 완전한 하위 호환성을 확보한다.
   - **$K=2$ 분지:** Research 005 검증 완료 코어(`logit_gamma` 볼록 링크, `trans_net (2→8→2)`, `d_regime`, `m_regime`, $\sigma_{K2} \in [0.015, 0.045]$ 안장점 차단, 조→세 Sobolev-RKHS EM 8/12스텝, 아핀-완비 부모 대수 `[1, u, tanh(2u), u^2, u*a]`, 부호-대칭 4-시작점 경쟁, 17-차원 Fourier-Polynomial Parent-OFF 봉인, 폐루프 4-스텝 분석-합성 질의 필터링).
   - **OOD 유계 기저 보강:** $K=2$ 행동 기저에서 비유계 `a^3`를 제거하고 유계 글로벌 원자 `[1, a, tanh(w0*a), tanh(w1*a), tanh(w0*a)^2, sin(w2*a), cos(w2*a), sin(w3*a), cos(w3*a)]` (`D_a = 9`)를 사용한다.
2. **예측 공간 BMA:** 반대 부호 $K=2$ 시작점(`+ / -`)은 사실 지원 HMM 라플라스 주변우도로 승자 분지만 채택하고, 서로 다른 구조 모형(`M0_K1, Base_K1, [Op_K1, Joint_K1], M0_K2, Base_K2, [Op_K2, Joint_K2]`)은 **예측 공간**에서 $\pi_m$으로 결합한다.
3. **절제 암 6종 + 기준선 3종 구현:**
   `Rev4_LCEBOF`, `Rev4_LCEBOF_Blocked`, `Rev4_LCEBOF_K1Only`, `Rev4_LCEBOF_K2Only`, `Rev4_LCEBOF_OpenLoop`, `Rev4_LCEBOF_NoSmooth`, `N1_Rev31_EBOF`, `B006_Delta_NLL`, `Copy_Init`.
4. **메타 학습:** `L_BMA + 0.5*L_K2_active + 0.25*L_K1_active` (순수 사실 3-튜플 쿼리 NLL, `AdamW`, `80 windows × B=4 × 3 gens × 48 = 46,080 transitions/job`, `FP64`, `grad_clip = 5.0`). 단, $K=1$과 $K=2$의 학습률 스케일(예: $K=1$ `lr=0.005`, $K=2$ 코어 `lr=0.025` 파라미터 그룹 분리)은 Stage R4-0 Smoke에서 수렴 안정성을 사전 확인하고 동결한다.

---

## 3. Stage R4-0 선행 게이트 및 감사 산출물

Kaggle R4-1 실행 전 반드시 아래 6개 게이트를 로컬 CPU에서 완료·기록한다:
1. **게이트 G-R4-1 (정확한 `C4a` 게이지 불변성):** `Rev4_LCEBOF`의 W1·W2 모두에서 $(w_{\text{inline}}, s_{\text{rms}}) \mapsto (-2.5 w_{\text{inline}}, 2.5 s_{\text{rms}})$ 최대 예측 차이 `< 1e-12`.
2. **게이트 G-R4-2 (Parent-OFF 독립 봉인):** 부모 번들 삭제 후 자녀 `predict_probe_effect` 동일성 `0.0`.
3. **게이트 G-R4-3 (W2 하드코딩 0 정적 감사 + 파라미터 예산 `<= 3,600`)**.
4. **게이트 G-R4-4 (W2 1D 중점 구적법 `G64 vs G128 < 1e-6` 신규 시드 `276001..276008` 확인)**.
5. **게이트 G-R4-5 (`Rev4_LCEBOF_K1Only` vs `N1_Rev31_EBOF` W1 정확 패리티 확인)**.
6. **게이트 G-R4-6 (36-job Smoke on `270001, 270002` — W1, W2, W_NULL):** 100% clone-resume 비트 일치, NaN/Inf 0, `COMPUTE_LEDGER_REV4_R40.json` 기록.

---

## 4. Stage R4-1 (W1 + W2 공동 게이트) 실행 및 독립 감사 반환 요구사항

Stage R4-0 통과 후 Kaggle에서 **Stage R4-1 (`W1` + `W2`, `276001..276008`, 9 암, 총 144 jobs, `6,635,520` 사실 전이, Pair 0)**을 실행하고, 아래 산출물을 GitHub 및 Google Drive에 SHA-256 readback과 함께 반환한다:

1. 독립 감사 보고서: `docs/protomind-next/PM_ASTRA_NEXT_REV4_R41_W1_W2_DEV_AUDIT_KO.md`
2. 원시 결과 아카이브(분할 매니페스트 + SHA-256 readback), 감사 코드·진단 JSON (자발 학습된 W2 `flip_probs`, `d_regime`, `m_regime`, `gamma`, `pi_K2`, `pi_op`, W2 `Unrelated` `cos²` 감사 포함), `All / In-Support / OOD` 3분할표.
3. 동결 판정 JSON: `R41_JOINT_PASS_READY_FOR_R42` 또는 `R41_GATE_FAILED_HOLD_R42` (실패 시 원시 진단과 함께 Codex Neon에게 즉시 반환).
