# TAU-Z-1 사건 단위 disagreement 임계값 동결 절차 (SPEC_FROZEN_PROPOSAL / NOT_APPROVED / NOT_EXECUTED)

2026-11-29 KST · 관측 완료 DEV 한정 · 결과(Y)를 읽지 않는 절차 · golden 자격과 별도 결과

## 1. 문제

- **사건 정의:** NSKE-3 사건 단위 문맥은 z_e = Σ_v ω_ev·ptp_v / Σ_v ω_ev이고, 뷰 v는 (모델 root, T) 40개다.
- **관측 DEV의 제약:**
  - SR-DEV-1의 관측 배열에서는 **모델 root와 환경 root가 일대일**이다. 모델 r은 환경 r에서만 평가되었다.
  - 따라서 한 사건에 대해 실제로 존재하는 뷰는 자기 모델의 5개 T뿐이다.
- **금지:** 서로 다른 환경 root의 probe를 같은 사건의 8개 모델 뷰처럼 묶으면 안 된다. 서로 다른 이력의 예측을 평균하게 되기 때문이다.

## 2. 주 절차: CROSS (제한적 실제 교차 평가)

- **설계:**
  - family마다 동결 모델 8개 × 환경 root {276001, 276004, 276007}이다. 첫 root부터 세 번째마다 고르는 규칙으로 정했고, 결과를 보고 고르지 않았다.
  - 총 48개 LEVEL 작업이며, 그중 대각 6개는 같은 런타임에서 다시 계산한다.
  - 관측 완료 환경이므로 신규 시드는 0이다.
- **구현:**
  - `ZipRemap`이 `run_job`이 읽는 체크포인트 이름만 `jobs/{f}_{r_env}_*` → `jobs/{f}_{r_model}_*`로 바꾼다.
  - 환경 자료 `eval_data/{f}_{r_env}.pt`는 그대로다. 그 밖의 읽기 요청은 거부한다(시험 Z07).
  - **`run_job`은 수정 없이 호출한다.** 평가자 목표(Y, PF)는 읽지 않는다.
- **게이트:**
  - identity_alt는 60개, ≤ 1e−12여야 한다.
  - 대각 작업은 replay_archived ≤ 1e−5여야 한다. 비대각은 보관 효과가 없어 기록만 한다.
- **계산(사전 행동 양만 사용):**
  - b_cv = Σ_k w_k·lev_c_nodes[k] (c ∈ {Mix, K1, K2})
  - ptp_v = max_c b_cv − min_c b_cv
  - w̄_v = mean_c Σ_k w_k (lev_c_nodes − b_cv)²
  - ω_v = W_T/8 · w̄_v
  - z_e = Σω·ptp / Σω
- **사건 identity 검사:**
  - 같은 환경 사건에 대해 8개 모델 작업의 `a_fact`와 노드 격자가 비트 단위로 같아야 한다. 다르면 묶지 않고 거부한다(Z03).
  - 모델 집합이 불완전하면 거부한다(Z04).
- **임계값:** τ_z(family) = 해당 family의 모든 사건 z_e의 중앙값이다. family마다 4,608 사건(3 환경 × 3 G × 16 법칙 × 32 probe)이다.
- **routing 금지:**
  - 임계값은 family마다 하나다. 동결 모델이 family별로 다르기 때문이다.
  - 환경 root나 법칙별 임계값은 만들지 않는다. 환경별 중앙값은 `per_environment_diagnostics_not_for_routing`으로 보고만 한다(Z02).
- **보조 보고:** 같은 환경에서 대각 모델만으로 계산한 중앙값을 보고하고, CROSS와 PROXY의 bin 일치율도 보고한다.

## 3. 대용 절차: PROXY (CROSS 미승인 시에만)

- **방법:** 기존 LEVEL 결과 ZIP(93bb4fa8…)의 대각 배열 16개로 계산한다. 모델 실행은 없다.
  - 사건마다 뷰는 자기 모델의 5개 T다.
  - τ_z = 사건 z의 중앙값, 라벨은 `TAU_Z_PROXY`다.
- **정당성:**
  - τ_z는 결과와 무관한 사전 행동 양으로 실행 전에 고정된다. 따라서 어떤 값이든 NSKE-3.1 판정의 타당성(제1종 오류 통제)은 유지된다.
  - 영향은 bin 균형과 검정력에 한정된다. 8모델 평균은 z 분포를 좁히므로, PROXY 값으로는 전향 bin이 한쪽으로 치우칠 수 있다.
  - 이 치우침은 실행 후 bin별 사건 수로 보고한다. 결과를 본 뒤 임계값을 바꾸지 않는다.

## 4. 결과 기록과 분리

- **결과 파일:**
  - CROSS: `TAU_Z_RESULT_CROSS.json`, 상태 TAU_Z_FROZEN_CANDIDATE
  - PROXY: `TAU_Z_RESULT_PROXY.json`, 상태 TAU_Z_PROXY_CANDIDATE
  - 실행 기록: `TAU_Z_RUN_RECORD.json`
- **golden과의 분리:** GOLDEN_REPLAY_RESULT.json과 섞지 않는다. 승인 문자열도 따로 쓴다(`TAU-Z-1 CROSS APPROVED` 또는 `TAU-Z-1 PROXY APPROVED`).
- **동결:** τ_z는 감사 후 SR-PROSPECTIVE-DEV 동결 목록에 해시와 함께 들어간다. 신규 환경 접근 전에 확정한다.

## 5. 검증과 비용

- **시험 8/8** (`tauz/TAU_Z_TEST_RESULTS.json`, 가짜 배열):
  - 벡터화한 z와 독립 루프가 1e−14 이내로 일치
  - 중앙값 분할, 사건 identity 혼합 거부, 불완전 모델 집합 거부
  - PROXY 라벨과 모드 혼합 거부, remap 범위
  - 승인 없음 → NOT_APPROVED
- **노트북:** `R006_TAU_Z_1_KAGGLE_CPU.ipynb`. 3개 셀 모두 승인 없이 중단한다.
- **비용(추정):**
  - CROSS: 48 작업 × LEVEL 1건(추정 60–120초) ≈ 0.8–1.6 CPU시간
  - PROXY: 수 분
- **NOT_EXECUTED:** 실제 교차 작업은 torch가 필요해 실행하지 않았다.
