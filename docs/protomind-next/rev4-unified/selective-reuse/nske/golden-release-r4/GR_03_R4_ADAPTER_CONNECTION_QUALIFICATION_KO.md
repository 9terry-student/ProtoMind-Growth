# R4 세계 연결: adapter와 연결 시험 (R4-CONNECTION-1)

2026-11-29 KST · 관측 완료 DEV 한정 · 신규 시드 0 · optimizer.step 0 · 실행기 v2/NSKE-3 계승(v3/NSKE-3.1)

## 0. 요약과 주장의 범위

| 층 | 세계 | 모델 뷰 | 상태 |
|---|---|---|---|
| **로컬 층** (이번에 실행) | **실제** frozen R4 세계(worlds.py). 관측 DEV probe를 비트 단위로 재생성 | **실제** 보관 Mix/K1/K2 노드 효과(A3), **실제** BL1(공개 prefix로 재계산). K1/K2/Mix **절대 수준은 대용값** | **14/14 통과** |
| **Kaggle 층** (준비 완료) | 같음 | **live** frozen 모델 8개 × 5 T (가린 query) | NOT_EXECUTED, 승인 대기 |

- **로컬 층 결과의 의미:** 실제 세계와 실행기 사이의 정보 경계가 맞물린다는 것을 보여 준다. **실제 R4 연결 성공의 주장은 아니다.**
- **기존 합성 시험(23/23)의 지위:** R4 연결의 증거로 쓰지 않는다.
- **로컬 층 정책 arm 점수(B = BL1 = .00768 등):** 대용 수준으로 계산한 값이다. 과학적 결과가 아니다.

## 1. adapter 구성

- **`r4_source.R4WorldSource`(세계 프로세스 안):**
  - 생성: worlds.probes와 같은 RNG 소비로 prefix(관측 5, 행동 4), 사실 행동 A, 대체 행동, 결과 Y를 만든다.
  - 공개: (사건 id, prefix, ν)만 공개한다. ν는 probe parity로 정해지는 설계 사실이다.
  - 봉인: A와 Y는 ledger 영수증이 selector 예측 commit에 묶인 뒤에만 서명된 사실로 공개한다.
  - 사건 id = (family, 환경 root, g, law, probe)이며, 한 번만 발급한다.
- **`ArchiveModel`(로컬 층 모델 프로세스):**
  - 입력: (사건 id, 공개 prefix)만 받고, 그 밖의 필드는 거부한다.
  - F: 보관 Mix 노드 효과 −n(b_k)를 노드 평균으로 중심화한다. 가법 효과이므로 A3가 사용한 F(A_fact) 상수가 정확히 소거된다.
  - w̄: 보관 3후보 효과의 E_ν g²다.
  - BL1: 동결 계수(β, 표준화)와 공개 prefix로 계산한다.
- **`LiveModel` / `r4_live`(Kaggle 층):**
  - 적응: run_job과 같은 순차 parent 사슬로 적응한다.
  - query: 마지막 행을 (o_last, 0, 0)으로 **가린** query에 동결 levels_parts를 적용한다.
  - 사전 계산: 행동이 selector와 무관한 비적응 설계이므로, 가린 prefix 일괄 사전 계산은 정보 경계를 바꾸지 않는다. selector는 발급된 사건의 뷰만 받는다.
- **지지 경험 S:** worlds.episode로 만든다(pm_astra_next.evaluation.data와 같은 식).
- **평가자:** 봉인 후 평가자 프로세스가 사건 id로 m(h)를 직접 계산한다.
  - 연결 시험: 보관 K32 m을 쓰고, 보관이 없으면 재구성한다(보관값과 ≤ 2.2e−16).
  - 전향: `evaluator_gl256.py`를 쓴다. 보관 K32와의 차이는 최대 1.06e−6이고 중앙값은 ~1e−16이다(`EVALUATOR_CHECK.json`).
- **실행기 v3(`sr_online3.py`, v2 보존):**
  - 뷰마다 사건 prefix 해시를 싣는다. selector가 (사건 id, prefix)로 다시 계산해 다른 사건의 뷰를 거부한다.
  - DECISION block은 TEST-0으로 기록하며 증거를 갱신하지 않는다.
  - Sham과 고정 대조는 같은 ledger 사건에서 결과를 읽지 않고 계산한다.

## 2. 로컬 층 시험 결과 (`r4/R4_LOCAL_TEST_RESULTS.json`, 14/14)

| ID | 요구 사항 | 결과 |
|---|---|---|
| R01 | adapter가 관측 세계를 정확히 재현 | W1, W2 각 1,536 probe의 A, Y, 대체 행동, o_last가 보관 A3 값과 **차이 0** |
| R02 | 예측 commit 전 실제 행동·결과 비공개 | 모델 입력은 (id, prefix)뿐. BL1(prefix 재계산) = 보관 b_L(차이 0). 중심화 F에 F(A) 상수 없음 |
| R03 | 모델 입력 allow-list | 현재 행동 필드를 넣으면 거부 |
| R04 | 실제 순차 갱신 경계 | DECISION block은 증거 불변, TEST 중 상태 해시 불변, TEST 중 갱신 거부, 사건당 1행 |
| R05 | 행동 지지와 ν | 384개 사실 모두 선언된 ν 지지 안, ν는 probe parity와 일치 |
| R06 | 빈 bin과 동일 예측 후보 | 빈 bin → DEFER INSUFFICIENT(n = 0). 대조와 같은 K1 → `identical_to_control`(결함 아님) |
| R07 | 모든 arm이 같은 경험 | B, Sham, 고정 대조, BL1의 TEST 토큰 집합 해시 동일. Sham은 같은 UPDATE 사건 사용 |
| R08 | 라벨 | world R4_OBSERVED_DEV_REPLAY, model ARCHIVE + 대용, live NOT_EXECUTED |
| R09 | 통제변수 부호 (실제 W1 자료, Mix, T24) | corr(ĝ_PL(A), Y − m) > .5, Var(Y − m − ĝ) < Var(Y − m) |
| R10 | 사전 행동 가중 | w̄ > 0, 노드 예측만 사용, 반복 호출 동일 |
| R11 | 정확한 사건 identity | 다른 사건의 prefix 해시를 가진 뷰 거부 |
| R12 | 중복 경험 방지와 격리 | 같은 id 재발급 거부, 다른 환경 사건 거부, 위조 사실 거부, TEST 전 봉인 거부 |
| R13 | 서명·원장·복구 | commit 직후 충돌, 공개 직후 충돌 + 세계 강제 종료 → ledger head와 arm 점수가 무중단 기준과 동일 |
| R14 | 순차 갱신과 고정 대조의 분리 | UPDATE 결과를 +0.3 이동하면 B의 동결 증거·순위는 바뀌고, Sham, 고정 대조, BL1의 TEST 수준은 비트 동일 |

- **보조 시험:**
  - NSKE-3.1 단위 시험 5/5 (`NSKE3_1_TEST_RESULTS.json`, CONTRACT_SHA256 aa3ea6d5…)
  - 평가자 점검 (`EVALUATOR_CHECK.json`)
- **이력:** 첫 실행(선형화 이전 NSKE-3.1)도 14/14였다. `R4_LOCAL_TEST_RESULTS_v0_preLinearizedPooled.json`으로 보존했다. 첫 실행은 기준 run의 프로세스를 종료하지 않아 인터프리터 종료 대기에 걸렸고, 시험 코드에 종료 처리를 추가했다. 최종 결과는 최종 코드(15:17:43 수정) 이후 15:21:56에 생성되었다.

## 3. Kaggle 층 (준비 완료, NOT_EXECUTED)

- **노트북:** `R006_R4_CONNECTION_1_KAGGLE_CPU.ipynb`. 승인 문자열은 `R4-CONNECTION-1 APPROVED`이고, 3개 셀 모두 승인 없이 중단한다. 실행기도 토큰 없이 NOT_APPROVED를 낸다.
- **K0:** 동결 생성기의 S와 가린 query prefix가 `eval_data/{f}_276001.pt`와 비트 단위로 같아야 한다(W1, W2).
- **K1:** 대각 모델에서 가린 query의 노드 수준과 사실 query의 노드 수준 차이가 ≤ 1e−12여야 한다(사실 행동 불변성 재확인).
- **K2:** 실행기 v3에 live 뷰(8 모델 × 5 T = 40뷰)를 넣는다. 환경 276001, 12 lane(384 사건)에서 다음을 확인한다.
  - TEST 상태 불변
  - arm 토큰 동일
  - 뷰 40개
- **주입 방식:** `sr_online3.model_proc`를 실행 시점에 live 모델 프로세스로 주입한다. 실행기 파일 자체는 바뀌지 않는다.
- **τ_z:** `tau_z.json`이 있으면 사용하고, 없으면 연결 시험 전용 값 1.0을 쓴다.
- **비용(추정):** live 수준 16 (모델, 환경) × LEVEL 1건 ≈ 0.3–0.6 CPU시간, BL1 적합 16회와 실행기를 더해 1 CPU시간 내외.
- **결과:** `R4_CONNECTION_RESULT.json`(golden, τ_z 결과와 별도)

## 4. 남은 위험과 미검증

1. live 뷰의 모델 입력이 (id, prefix)뿐이라는 것은 구조로 보장된다. 그러나 live adapter의 사전 계산 경로는 아직 실행되지 않았다(K0–K2).
2. **A frozen arm**(SR-DEV-1 contextual stack)은 연결 시험에 없다. 동결 stack 가중 산출물을 받아 arm으로 추가해야 한다(동결 전 필수).
3. 연결 시험은 환경 root 276001 하나다. 전향 64 환경의 shard 병렬화, 토큰 namespace, 저널 분리는 동결 전에 정의한다.
4. Kaggle에 `cryptography` 패키지가 없으면 노트북 첫 셀에서 멈춘다(HOLD).
