# ChatGPT 감사 인계서 — Research 006 NSKE 최종 준비 (Phase A–F)

2026-11-29 KST · 작성: Claude · 대상: ChatGPT 독립 감사 및 GitHub 게시

## 0. 입력의 한계 (먼저 확인할 것)

- **ChatGPT 독립 리뷰를 읽지 못했다.** `NSKE_CHATGPT_INDEPENDENT_REVIEW_KO.md`(GitHub 7a7b3d83…)는 private 저장소라 이 세션에서 열 수 없었다. 감사 지적은 사용자 요청서의 요약을 기준으로 반영했다.
  - K32 중심화와 모집단 중심화의 구별
  - 평균 후 손실 집계
  - 1e−9 knife-edge
  - 미검증 실행기 경로
  - 512 경험 한계
  - 반복 결과의 조건부 독립성

  원문과 대조해 빠진 지적이 있는지 확인해 주기 바란다.
- **SR_DEV_ARRAYS.npz를 읽지 못했다** (121.7 MB, sha d9306091…, Drive 깊이 8). Phase B의 τ_z 수치는 미산출이다. Phase E 정보량은 SR_DEV_RESULTS 보고서의 root별 위험으로만 계산했다.
- **torch가 없다** (클라우드·PC VM 모두). golden replay의 실제 경로는 NOT_EXECUTED다.

## 1. 핵심 주장과 검증 방법

| # | 주장 | 근거 | 감사 방법 |
|---|---|---|---|
| A1 | 모든 후보 효과는 가법적 F(h,a)−F(h,b)이므로 ĝ는 실제 A와 무관하게 사전 계산할 수 있다 | A3 predict.query_parts, eval_r41.get_prediction | 소스 검토 |
| A2 | 실행기의 np.interp + GL32 중심화 편향은 실제 모델에서 최대 1.75e−3(Mix 5.8e−4) | work/cv_pwl_audit.json | 재실행 또는 식 검토(∫L dν − I_GL32) |
| A3 | ĝ_PL은 사용 함수에 대해 E_ν ĝ = 0이 정확하다 | 닫힌형 증명, D14 | 증명 검토 |
| A4 | 실제 Mix 분산비: W1 .13–.25, W2 .91–.99. 합성 0.8t는 과대평가 | work/cv_audit_3.json. 사실 결과 검증비 .966–1.012 | 표 대조 |
| A5 | "I80"은 I48과 대수적 동치(독립 대조 아님) | NSKE3_01 §2 | 논증 검토 |
| B1 | θ_view = θ_ens + Var_w(b_j) − Var_w(b_c) | D13 | 대수 |
| B2 | pooled 정규화는 사전 행동 양만으로 계산하며 NSKE-1 규칙을 바꾸지 않는다 | D19, D22 | 코드 nske3.evaluate_rows |
| C1 | 1e−9 knife-edge는 전 계수를 표시한다. ρ = δ_q/(η/q), η = 1.5e−11 | G01–G03 | 계산 |
| C2 | BIT_EXACT만 자격 통과. NUMERIC_EQUIVALENT는 HOLD | NSKE3_03 §2, §6 | 판정표 검토 |
| D1 | 합성 실행기 23/23, v1 31/31 재확인, 원본 보존 | ONLINE2_TEST_RESULTS.json, V1_RERUN_RESULTS.json | `python3 -u test_online2.py` |
| E1 | 환경을 늘려도 selector별 경험은 512/G로 고정. 256/bin의 충분성은 관측 자료로 결정할 수 없다(0–83%) | work/within_env_information_*.json | 가정(RMS 상·하한) 검토 |
| F1 | 같은 잠재 상태 fork 반복은 Var_{z\|h}(m_z)를 남긴다. W2 평균 C가 τ_abs의 28–52% | work/latent_cov.json | 식과 W2 사후 계산 검토 |

## 2. 특히 감사가 필요한 판단

1. **ĝ_PL 채택과 ĝ = 0 병행:** ĝ_PL이 주 판정이고 ĝ = 0은 민감도 보고다. 반대로(ĝ = 0 주 판정) 해야 하는지 판단을 바란다. W2에서는 이득이 작다(분산비 .91–.99).
2. **pooled 가중 θ_SR을 주 추정 대상으로 정한 것:** SR-DEV-1과의 정합을 근거로 삼았다. 사건 정규화(각 사건 동일 가중)를 주로 해야 하는지 판단을 바란다.
3. **PD-H4 재설계:**
   - (a) 0회 shadow를 무결성 게이트로 내리고, Rademacher 부호 귀무 보정으로 대체했다.
   - (c)/(d)의 분모를 평가자 사후 oracle 검출력 ≥ .8로 나누었다.
   - 이 기준이 결과 의존적 분모가 되지 않는지 검토를 바란다. 결정에는 쓰지 않고, 정의는 실행 전에 동결한다.
4. **DECISION block 32 probe:** 보조 TEST(TEST-0)로 재정의했다.
5. **실행기:** HMAC 키를 오케스트레이터(ledger)가 가진다. 오케스트레이터 위조에 대한 방어가 세계 서명, selector 결합 검증, 미커밋 토큰 seal 거부로 충분한지 검토를 바란다.
6. **NSKE_05 대체 사항:** ≤1e−15 허용과 1e−9 규칙을 SR-GOLDEN-1이 대체했다. 기존 파일은 보존했다.

## 3. 파일

- **문서:** NSKE3_00(최종 보고서), 01–09
- **NSKE3_10_CODE_AND_RAW_RESULTS.zip:** code/, golden/, nske3/, online2/, nb/, work/
- **NSKE3_11_EVIDENCE_MANIFEST.json:** FINAL_PREPARATION 모든 파일과 ZIP 내부 파일의 SHA-256
- **노트북:** R006_SR_GOLDEN_1_REPLAY_KAGGLE_CPU.ipynb. 승인 문자열이 없으면 첫 셀에서 중단한다.
- **체크포인트:** NSKE3_CHECKPOINT_00.zip (중단 복구 시점 전체)

## 4. GitHub 게시 요청

- `docs/protomind-next/rev4-unified/selective-reuse/nske/final-preparation/` 아래에 문서 00–09, 매니페스트, 노트북을 게시해 주기 바란다. ZIP은 해시만 기록해도 된다.
- 게시 후 SHA-256 readback을 해 주기 바란다.
- Claude 측 상태는 NOT_PUBLISHED다(세션에 GitHub 계정이 연결되어 있지 않음).

## 5. 요청하지 않은 것

- golden replay, R4 연결 시험, 64 환경 실행, 신규 시드 접근은 요청하지 않는다. 각각 별도 사용자 승인이 필요하다.
