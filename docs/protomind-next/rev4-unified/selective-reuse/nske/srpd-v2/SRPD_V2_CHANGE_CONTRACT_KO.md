# SRPD V2 변경 계약 (V1 → V2) — 기준 불변 선언

기준일: 2026-11-30 KST · 대상: `SRPD_EXECUTION_PACKAGE_V2` (RUNNER_VERSION `SRPD-V2-QUALIFY-CANDIDATE`)
계승 대상: `SRPD_EXECUTION_PACKAGE.zip` (V1, ZIP SHA-256 `af944d8da38dd68d3eee709d5e9ea74166a486f38124f42af885304085abb3d3`, package_sha256_of_files `94714d75…`). V1 패키지와 V1 노트북(`SRPD_KAGGLE_CPU_LOCKED.ipynb`, `1cfd59ec…`)은 바꾸지 않았다.

## 1. 바뀌지 않은 것 (명시적 불변)

| 항목 | 값 | V2에서 |
|---|---|---|
| 공통 τ_z | 0.10472840190589361 (`SRPD_COMMON_TAU_FREEZE.json`) | 불변 |
| δ | 6.25e-4 | 불변 |
| PD-H1–H3 r, α | A_frozen 0.95 / Sham 0.98 / Fixed 1.00, Holm α = 0.05 단측 | 불변 |
| PD-H4 R₀, α | b 0.10 / c 0.50 / d 0.90, 각 0.0125 단측 | 불변 |
| 부트스트랩 | B = 9999, 환경 단위 family 내 재표본, Welch-t와 bootstrap-t 중 보수 쪽 | 불변 |
| NSKE 결정 규칙 | α 0.05, k 3, n_min 16 | 불변 |
| 설계 | W1 32 + W2 32 환경, G 3, law 16, UPDATE p 0–31 / DECISION 32–63 / TEST 64–127 | 불변 (OFFICIAL은 V2에서 잠금) |
| 예산 | OFFICIAL: 경험 상한 2,039,808, 24 CPU-h, 6 h wall, 8 worker, 4 GiB/worker, 32 GiB 저장 · QUALIFY: 6 CPU-h, 5 h wall, 4 GiB, 16 GiB | 불변 |
| Golden 허용오차 | TOL_IDENTITY 1e-12, TOL_REPLAY 1e-5, BIT_EXACT, shape (3,5,16,32,32) | 불변 (overlay 앞뒤 동일성을 코드로 검사) |
| live 검사 허용오차 | I0 ≤ 1e-10, I1·I2 ≤ 1e-12 | 불변 |
| 계승 판정 | SRPD_ENGINEERING_HOLD, CROSS_RUNTIME_HOLD, 64환경 NOT_APPROVED/NOT_EXECUTED, Golden v1.2 = Colab fingerprint 한정 SINGLE_RUNTIME_QUALIFIED | 불변 |
| AMD-1 | PROPOSED_NOT_ADOPTED (민감도 줄로만 계산) | 불변 — 공식 채택하지 않음 |
| 동결 의존성 | `deps/online2/sr_online2.py`, `deps/r4/*`, `deps/nske*`, `deps/r006lvl_pkg/*`, `deps/srcA3/*`, `deps/src/*`(기존 13개), `data/*`(V1) | 바이트 불변 |

## 2. 바뀐 것 (공학 수정만)

모든 변경은 실행기·검증·복구·보고 경로에 대한 것이다. 어느 것도 판정 기준이나 과학적 결과를 바꾸지 않는다.

| 결함 | 변경 | 파일 |
|---|---|---|
| E01 | Golden v1.2를 실제 구성(v1.1 ZIP + overlay 2개 + stage0a.verify + 기록된 인자)으로 바이트 고정 조립·실행·이중 판정 | `srpd/srpd_golden12.py`, `deps/golden12/*` |
| E02 | I0(8개 모델 뷰)·I1(5종)·I2(3종)+구조 검사, 대표 (g,T,k)·p·law 조합 | `srpd/srpd_live_checks.py`, `srpd_store.py` |
| E03 | Golden worker와 같은 절차의 worker fingerprint, 실패 시 FingerprintError(대체값 없음) | `srpd/srpd_runtime.py` |
| E04 | `verify_env` 전체 검증, 검증되지 않는 ENV_RESULT 덮어쓰기 거부, store·sidecar 원자적 기록, ledger key 1회 원자 생성 | `srpd/srpd_driver.py`, `srpd_store.py` |
| E05 | `create_once`, `exclusive`(flock), SHARD_PLAN, 환경별 lock | `srpd/srpd_runtime.py`, `srpd_launch.py` |
| E06 | BudgetGuard(/proc CPU 합·RSS·저장·wall), 초과 시 BUDGET_BREACH + SIGKILL + STOP + 분석 생략 | `srpd/srpd_runtime.py`, `srpd_launch.py` |
| E07 | 완전성 gate, Sham USEFUL_ACCEPT 보조 보고, UPDATE_VALUE_CLAIM, GR04/AMD1 동시 계산(binding 기본 GR04) | `srpd/srpd_stats.py` |
| E08 | QUALIFICATION_RECORD {body, body_sha256} 결합과 `check_qualification` 9종 거부 | `srpd/srpd_kaggle_runner.py` |
| N1 | OFFICIAL 승인값을 환경변수로도 전달(spawn world) | `srpd/srpd_common.py` |
| N2 | preflight가 패키지만으로 재현되도록 store 직접 생성, mu 보관 배열·compute_tauz 동봉, 패키지 상대 경로 | `srpd/srpd_preflight.py`, `data/archive_mu/*`, `deps/tauz/*` |
| N3 | oracle 접근 기록을 `oracle_access.jsonl`에 fsync, 재시작 시 복원 | `srpd/srpd_exec.py` |
| N4 | issue–commit 사이 충돌 시 같은 token·query·ticket 재발급(`reissue`) | `srpd/srpd_exec.py` |
| N5 | `contract_constants` json 왕복, launcher STOP 기록 순서 | `srpd/srpd_kaggle_runner.py`, `srpd_launch.py` |
| N6 | `ledger_key` 상위 디렉터리 생성 | `srpd/srpd_driver.py` |
| **N7** | ledger 꼬리 복구 R1(부분 줄 절단)·R2(anchor 한 칸 뒤 → 전진), world journal·oracle log 부분 줄 절단. 복구마다 `tail_recovery.jsonl` 기록, `verify_env`가 ledger와 결합 확인. 그 밖의 불일치는 계속 거부. `sr_online2.py` 불변 | `srpd/srpd_recovery.py`(신규), `srpd_exec.py`, `srpd_driver.py` |
| **N8** | stage_lock 기록 뒤·world 통지 전 충돌 → 재개 시 같은 인증 통지 재전송(world는 같은 단계 재통지를 no-op 처리). seal 뒤 충돌 → world는 같은 공개를 재응답(두 번째 seal 기록 없음), ledger에 test_sealed / evaluation이 있으면 재계산 값이 같은지 확인만 하고 다시 쓰지 않음 | `srpd/srpd_exec.py` |
| **N9** | live 경로가 import하는 동결 R4-1 source `stable_k1.py`, `verify_unified.py`, `ref3.py`를 R4-1 ZIP에서 manifest(daadbf95) SHA 확인 후 바이트 그대로 추가(13 → 16개). 대조 개수 상수화 | `deps/src/*`, `srpd/srpd_kaggle_runner.py`, `srpd_common.py` |
| 감사 001 | live worker(world·oracle·selector·evaluator) 각 프로세스 안에서 import 출처 검사 → `worker_import_origins_ok` 무결성 flag | `srpd/srpd_exec.py`, `srpd_driver.py` |
| 감사 001 | 보고 전용 필드: OCCUPANCY(family×G×bin), PD-H4 하위 기준별 family-balanced ratio(가중 분자/가중 분모), 후보별 개수 | `srpd/srpd_stats.py` |
| 노트북 | runner를 별도 session으로 실행하고 감시 스레드가 출력 없이도 timeout에 killpg, 결과 ZIP에서 입력 사본(`tau_in`) 제외 | `build_notebook.py`(패키지 밖) |

## 3. 판정 경로에 영향이 없다는 근거

- 통계: `srpd_stats.py`의 변경은 반환 dict에 **보고 전용 키**(OCCUPANCY, `family_balanced_ratio`, `candidate_breakdown`)를 더한 것뿐이다. `state`, `classification`, bound, Holm 순서를 계산하는 코드는 바뀌지 않았다. T14와 P23이 같은 입력에서 같은 분류를 낸다.
- 실행기: N7·N8은 충돌 뒤 **재개 경로**만 바꾼다. 세 가지 kill 계획(31회 SIGKILL)으로 재개한 환경의 rows·frozen·Sham이 충돌 없는 기준 실행과 **완전히 같다**(T13).
- N9: 추가한 source는 R4-1 원본과 바이트가 같다. Golden v1.2도 같은 28개 source를 쓴다(stage0a.verify).

## 4. 허용되지 않은 것 (V2에서 하지 않음)

새 공식 root 0 · 64환경 실행 0 · 새 probe 0 · 독립 확인 집합 접근 0 · 모델 훈련 0 · optimizer.step 0 · 성공 기준 변경 0 · AMD-1 공식 채택 0 · 기존 판정 변경 0 · OMEGA 통합 0. OFFICIAL은 `OFFICIAL_ENABLED = False`로 잠갔고, 어떤 승인 파일로도 풀리지 않는다.
