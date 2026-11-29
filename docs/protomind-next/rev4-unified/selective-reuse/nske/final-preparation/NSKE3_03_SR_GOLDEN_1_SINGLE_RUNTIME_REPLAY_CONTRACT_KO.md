# SR-GOLDEN-1 단일 런타임 golden replay 동결 계약 (FROZEN_PROPOSAL / NOT_APPROVED / NOT_EXECUTED)

2026-11-29 KST · 관측 완료 DEV 한정 · 신규 환경 시드 0 · optimizer.step 0 · 기존 판정 기준 변경 0

- **실행 조건:** 사용자의 명시적 승인 이후에만 실행한다. 노트북의 첫 코드 셀은 승인 문자열이 없으면 어떤 입력도 읽지 않고 종료한다.
- **NSKE_05와의 관계:** NSKE_05(단일 런타임 자격 초안)는 보존한다. 이 계약은 감사에서 드러난 두 결함을 대체한다.
  1. "≤ 1e−15 허용"은 비트 일치와 수치 허용을 혼동한다.
  2. KNIFE_EDGE "1e−9 미만"은 모든 계수를 경계로 판정한다.
- **유지:** CROSS_RUNTIME_HOLD와 교차 실행 1e−8 기준은 그대로다.

## 1. 대상과 반복

| 작업 | 선택 근거 |
|---|---|
| W1 276001, 276002, 276005, 276007, 276008 | 역사적 교차 실행 불일치 5건 (A3 11/16 중 W1 실패 전부) |
| W2 276001 | 역사적 일치 1건(통제) |

- 각 작업을 **같은 세션·같은 호스트**에서 두 번, 매번 새 `python -I` 프로세스로 실행한다(run1, run2). 두 run 사이에 상태를 공유하지 않는다.
- 각 run은 parent 사슬(G1/T… → G2 → G3)을 그 run 안에서 새로 계산한다. 역사적 parent를 주입하지 않는다.
- 작업 함수는 동결된 `r006lvl.levels.run_job`을 **변경 없이** 호출한다(canary=False).
- `job_wrapper.py`는 원 함수를 호출한 뒤 출력을 detach 복사해 저장할 뿐이다. 수치 경로를 바꾸지 않는다. 저장 대상은 다음과 같다.
  - `Unified.adapt`와 `eval_r41.adapt`가 돌려준 모든 parent(정규화 후)
  - 도달 가능한 `unified.canonical` 호출의 입력(raw)과 출력

## 2. 일치의 정의 (실행 전 확정)

| 등급 | 정의 | 자격에서의 의미 |
|---|---|---|
| BIT_EXACT | dtype, shape이 같고 모든 원소의 비트 패턴이 같다(−0.0 ≠ 0.0, NaN payload 비교) | 통과 |
| NUMERIC_EQUIVALENT | 비트는 다르지만 dtype·shape·비유한 패턴이 같고 \|x−y\| ≤ 1e−12 + 1e−12·\|x\| | **불통과** (SINGLE_RUNTIME_NUMERIC_ONLY = HOLD) |
| DIVERGENT | 그 밖의 모든 경우(키 집합·dtype·shape 차이 포함) | 불통과 |

- **비교 단위:**
  - `.npz`는 파일 바이트가 아니라 **복호한 배열**로 비교한다. 파일 SHA-256 일치 여부는 별도로 보고한다. 압축·zip 메타데이터 차이는 판정에 쓰지 않는다(검증기 시험 G05).
  - JSON 부속 파일은 선언된 메타데이터 키를 제외하고 수치 leaf를 정확히 비교한다. 제외 키는 seconds, wall/cpu_seconds, timestamp, started, finished, hostname, pid, path, out, npz_sha256, tmpdir다.
  - 로그(.log/.txt)는 판정에서 제외한다.
- **비교 대상(작업마다):** `lev_*.npz`(수준·노드 수준·효과·pi·사실 배열), `parents_*.npz`, `canon_*.npz`, `job_*.json`(in-run 검사 수치)
- **in-run 게이트(두 run 모두):** identity_alt ≤ 1e−12 (r006lvl `TOL.identity`, 불변)

## 3. 입력·소스 동일성 (불일치 시 INVALID_RUNTIME, 작업 실행 전 중단)

| 항목 | SHA-256 |
|---|---|
| R4-1 ZIP (1,051,736,820 B) | 0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e |
| R4-1 source manifest와 개별 소스 파일 | `stage0a.verify`가 ZIP 내부 manifest로 전부 확인 (기존 절차) |
| LEVEL 결과 ZIP (선택, 보고용) | 93bb4fa87d2ad99c3039e76d35b82d41303a88f5f7cb7df8bd4eaae3d7814c26 |
| A3 결과 ZIP (선택, 보고용) | 90bc49369898ac265dda5b1a3b11a2ff5b9fef796c4dc85b57245ae1e8ea1ed0 |
| 실행 패키지 SR_GOLDEN_1_PACKAGE.zip | ddcd82300780af8a1a9ea80cb4390c3f9155c046d0c0c5ffc66834fab3273c1f |

- 패키지 구성: golden/, r006lvl/, a3/stage0a. a3와 r006lvl은 기존 LEVEL 패키지와 바이트가 같다.
- 소스 트리 해시(*.py 정렬 SHA 연쇄)를 결과에 기록한다.

## 4. 런타임 fingerprint

- **기록 시점:** run1 전, run1과 run2 사이, run2 후.
- **identity 블록:** 해시가 하나라도 다르면 INVALID_RUNTIME이다.
  - CPU: vendor, model name, family/model/stepping, microcode, flags 해시, 논리 CPU 수
  - OS: platform, libc
  - Python 버전
  - NumPy, SciPy, Torch: 버전과 패키지 안의 모든 shared library SHA-256
  - `np.show_config` 해시, `torch.__config__.show()`, parallel_info
  - 스레드 수(torch intra/interop = 1), deterministic algorithms 여부
  - 스레드 환경변수 OMP/MKL/OPENBLAS/NUMEXPR = 1, PYTHONHASHSEED = 0
  - MKL_CBWR와 MKL_ENABLE_INSTRUCTIONS의 **현재 값을 기록만** 한다.
- **주 실행:** MKL_CBWR를 설정하지 않는다(역사적 실행과 같은 native 경로).
  - MKL_CBWR = AVX2 고정 실행은 수치 경로를 바꾸므로 주 판정에 쓰지 않는다. 필요하면 별도 승인을 받아 보조 실행으로 분리 보고한다.
- **canonical 규칙** `round(v·2^32)/2^32`과 모델 수치 연산은 변경하지 않는다.

## 5. KNIFE_EDGE (정규화 경계 거리)

- q = 2⁻³², s = v/q다. 가장 가까운 반올림 경계까지의 거리를 quantum 단위로 쓴다.

  δ_q(v) = |frac(s) − 1/2| ∈ [0, 1/2]

  q가 2의 거듭제곱이므로 v/q는 정확한 연산이다(|v| < 2²⁰일 때 s < 2⁵²).
- 섭동 η가 v를 경계 너머로 옮길 수 있는 필요조건은 δ_q·q ≤ η다.
  - **ρ(v) = δ_q(v) / (η/q)**, KNIFE_EDGE ⇔ ρ ≤ 1
  - **η = 1.5×10⁻¹¹로 지금 동결한다.** 역사적 최대 raw K2 계수 교차 차이 1.48e−11(G2 law 0)을 올림한 값이다. η/q = 0.0644 quantum이다. frac이 균등하면 기대 표시율은 12.9%다.
- 기존 1e−9 규칙은 1e−9/q = 4.29 quantum > 1/2이므로 모든 계수를 표시한다(시험 G01). 폐기 제안한다(기존 문서는 보존).
- **역사적 쌍 확인:** 보관값 15.99832606362179와 WSL 값 15.99832606385462는 모두 2⁻³²의 정수배이고 정확히 1 quantum 차이다(G02).
- **용도:**
  1. 같은 런타임 replay에서는 KNIFE_EDGE와 무관하게 BIT_EXACT여야 한다.
  2. raw 계수 분포의 ρ 최솟값과 표시율을 보고한다.
  3. 교차 런타임 비교에서 canonical 1칸 차이를 분류한다.
     - "설명됨": 두 raw 값이 같은 경계를 사이에 두고 차이가 ≤ η다.
     - "미설명": 그 밖의 경우(G03).
- **보고 범위:** 이 분류는 원인 진단 보고다. CROSS_RUNTIME 판정과 1e−8 기준을 바꾸지 않는다.

## 6. 판정 (동결)

| 판정 | 조건 |
|---|---|
| INVALID_RUNTIME | 입력 해시 불일치, fingerprint identity 변화, 작업 실패·시간 초과 |
| **SINGLE_RUNTIME_QUALIFIED** | 6 작업의 모든 비교 파일이 BIT_EXACT이고, 두 run의 in-run 게이트가 모두 통과 |
| SINGLE_RUNTIME_NUMERIC_ONLY | DIVERGENT는 없으나 NUMERIC_EQUIVALENT가 하나 이상 (HOLD) |
| SINGLE_RUNTIME_FAIL | DIVERGENT 또는 게이트 실패가 하나 이상 |

- **보고 전용 항목:**
  - 역사적 A3와의 차이: run1의 노드 효과 vs 보관 A3 `*_n`, 1e−8
  - KNIFE_EDGE 통계
  - parent·canonical trace 커버리지: canonical 재바인딩이 0이면 `NOT_REACHABLE_BY_REBINDING`으로 기록한다. 이 경우에도 parent 정규화 후 값의 비트 비교는 유효하다.
- **불변:** 결과와 무관하게 CROSS_RUNTIME_HOLD, A3 11/16, STAGE0A_SCIENTIFIC_FAIL은 바뀌지 않는다.
- **자격의 범위:** `SCOPE = SINGLE_RUNTIME(<fingerprint identity sha256>)`로 기록한다. 다른 런타임에서 재현된다고 주장하지 않는다.

## 7. 실행 환경과 Kaggle 고려

- **WSL2:** 이 세션에서 접근할 수 없다(PC 쪽 shell에 연결 폴더 마운트 실패, torch 없음). 사용자가 WSL2에서 같은 패키지를 실행해도 되며, 판정 규칙은 같다.
- **Kaggle CPU 검증기:** `R006_SR_GOLDEN_1_REPLAY_KAGGLE_CPU.ipynb`(SHA-256 ae9bd85f…)
  - 패키지는 base64로 내장한다.
  - R4-1 ZIP 또는 parts를 자동 탐색한다.
  - 기존 `stage0a.verify`로 소스를 추출하고 검증한다.
  - A3 결과 ZIP이 있으면 6개 pred 파일만 꺼내 보고용 비교에 쓴다.
- **호스트 변동:**
  - Kaggle은 세션마다 다른 CPU(세대, ISA, microcode)에 배정될 수 있다. 그래서 두 run을 **한 세션 안에서** 실행하고 fingerprint를 세 번 확인한다.
  - 다른 세션의 재실행은 교차 호스트 문제이며 이 자격의 일부가 아니다.
  - 세션 중 호스트가 바뀌는 일은 정상적으로는 없다. 바뀌면 INVALID_RUNTIME이다.
  - SR-PROSPECTIVE-DEV는 자격을 얻은 바로 그 fingerprint에서만 실행한다(NSKE_05 §2-5의 shard 전후 golden 카나리 유지).
  - Kaggle 세션에서 자격을 얻었더라도 전향 DEV를 별도 세션에서 돌리면 fingerprint가 다를 수 있다. 그 경우 전향 실행 시작 전에 같은 세션에서 golden 카나리 1건을 비트 일치로 확인해야 한다.
- **Kaggle 기본 스택:** torch 버전은 실행 시점의 기본값이며 fingerprint로 기록한다. 역사적 2.10.0+cpu와 다를 수 있고, 차이는 역사적 비교(보고 전용)에만 영향을 준다.

## 8. 검증 상태 (이번 세션)

- **검증기 시험 16/16** (`golden/GOLDEN_VERIFIER_TEST_RESULTS.json`, torch 없는 가짜 작업):
  - KNIFE_EDGE 4건
  - 비교기 6건(메타데이터 분리, 1 ulp, −0.0, 1e−6, shape/dtype, 비유한 패턴, JSON 메타)
  - fingerprint 1건
  - 오케스트레이션 5건(결정적 → QUALIFIED, 비결정 → FAIL, 1 ulp drift → NUMERIC_ONLY, crash → INVALID, 입력 해시 불일치 → 작업 전 INVALID)
- **승인 guard:** 노트북 첫 셀이 승인 문자열 없이 실행 중단되는 것을 확인했다.
- **NOT_EXECUTED:** torch 경로(job_wrapper의 실제 run_job 호출, parent/canonical 포착)는 이 세션에 torch가 없어 실행하지 않았다. 첫 승인 실행이 그 경로의 첫 실행이다. 포착 실패 시 처리는 위에 정의했다.

## 9. 비용

- 근거: 관측 benchmark는 1 모델×환경 P128 기준 63.3 CPU초다.
- 6 작업 × 2 run ≈ 12 × 70초 ≈ **15 CPU분**이다. R4-1 ZIP 검증(1.05 GB 해시)과 추출을 더해도 1 CPU시간 미만이다.
- 출력은 lev npz 비압축 약 35 MB × 12 ≈ 0.45 GB이고, parent·canonical trace는 작다.
- 과금 작업은 제출하지 않았다.
