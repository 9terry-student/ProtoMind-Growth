# SR-GOLDEN-1.1 golden replay 실행기 release (FROZEN_PROPOSAL / NOT_APPROVED / NOT_EXECUTED)

2026-11-29 KST

- **유지되는 것:** SR-GOLDEN-1 계약(NSKE3_03)의 BIT_EXACT 기준, 판정 의미, 입력 해시, 6개 작업, CROSS_RUNTIME_HOLD는 바꾸지 않는다.
- **이번 변경:** 감사가 지적한 실행기 결함만 고쳤다.
- **원본 보존:** v1.0 노트북과 패키지는 덮어쓰지 않았다.

## 1. 버전과 해시

| 산출물 | v1.0 (보존) | **v1.1 (배포 후보)** |
|---|---|---|
| 노트북 | R006_SR_GOLDEN_1_REPLAY_KAGGLE_CPU.ipynb `ae9bd85f…` | R006_SR_GOLDEN_1_1_REPLAY_KAGGLE_CPU.ipynb (GR_09 매니페스트) |
| 패키지 | SR_GOLDEN_1_PACKAGE.zip `ddcd8230…` | SR_GOLDEN_1_1_PACKAGE.zip (GR_09) |
| run_golden.py | `b1f970a3…` | golden11/run_golden.py |
| job_wrapper.py | `b10f919e…` | golden11/job_wrapper.py |
| compare.py | `9f54ab9b…` | golden11/compare.py |
| 신규 | — | golden11/validate.py |

v1.0 파일 전체의 SHA-256 목록은 `ORIGINAL_GOLDEN_V1_SHA256.txt`에 있다.

## 2. 수정한 결함

| # | 결함 (v1.0) | v1.1 처리 | 시험 |
|---|---|---|---|
| 1 | 존재하는 파일끼리만 비교. 두 run에서 같이 빠진 파일·키는 "일치" | 정확한 6 작업 × 2 run의 job 디렉터리 집합, 작업별 필수 파일 4개(lev, parents, canon, job JSON) 검사. 여분 파일도 실패 | H06, H07 |
| 2 | 수준 배열 schema 미검사 | 22개 key의 정확한 집합, shape (3,5,16,32[,32]) 등, float64, 유한성 | H04–H06 |
| 3 | identity_alt 일부만 있어도 통과 가능, replay 레코드 미검사 | identity_alt 60개((g,T,cand) 유일, ≤ 1e−12)와 replay_archived 15개((g,T) 유일, 4개 필드 ≤ 1e−5, r006lvl 기존 허용치)의 완전성. 비-canary 목록은 비어 있어야 함 | H08–H10 |
| 4 | parent trace "호출 1회 이상이면 COMPLETE" | Unified.adapt 15회 + eval_r41.adapt 15회, parents/u000–u014·k000–k014 전부 비어 있지 않음 | H11 |
| 5 | canonical 미포착과 실제 누락 미구분 | 재바인딩 0 → NOT_REACHABLE_BY_REBINDING(허용, 보고). 재바인딩 > 0인데 포착 0 → **누락(실패)**. 기록된 호출 수와 trace 일치 | H12, H13 |
| 6 | 기존 결과 디렉터리 재사용 가능 | 결과 디렉터리와 작업 출력 디렉터리가 비어 있지 않으면 거부 | H18 |
| 7 | timeout 시 예외로 종료, 결과·로그 없음 | timeout → SINGLE_RUNTIME_FAIL(RUN_ABORTED_TIMEOUT), 부분 stdout/stderr 보존. 비정상 종료 → RUN_ABORTED_RC, 로그 보존 | H16, H17 |
| 8 | fingerprint를 오케스트레이터만 수집 | 각 worker가 torch 설정 후 자기 fingerprint와 결정론 설정(torch 스레드 [1,1], deterministic algorithms, 스레드 환경변수, PYTHONHASHSEED)을 기록. 12개 worker identity가 모두 같고 설정을 만족해야 함 | H14, H15 |
| 9 | 승인 guard가 첫 셀에만 있음 | **모든 코드 셀**이 승인 문자열을 확인. 실행기도 `--approval` 토큰 없이는 NOT_APPROVED(입력 미열람) | H19, H21 |
| 10 | fixture 실행 결과가 자격처럼 읽힐 수 있음 | fixture 판정에는 `FIXTURE:` 접두어를 강제 | H01 |
| 11 | 두 run 모두 빈 canonical 압축을 DIVERGENT로 처리 | 빈 키 집합끼리는 일치로 처리. 비어 있는 것이 허용되는지는 validate가 판정 | H13 |

**판정 의미 보완:** v1.0 계약은 작업 실패·timeout을 INVALID_RUNTIME으로 분류했다. v1.1은 요청에 따라 이를 **SINGLE_RUNTIME_FAIL**(RUN_ABORTED)로 기록한다. 둘 다 불통과이므로 기준이 완화되지 않는다. INVALID_RUNTIME은 입력 해시 불일치와 오케스트레이터 fingerprint 변화에만 남긴다.

## 3. 검증

- **검증기 시험 21/21** (`golden11/GOLDEN11_VERIFIER_TEST_RESULTS.json`). torch가 없어 전체 schema를 쓰는 가짜 작업으로 시험했다.
  - 결정적 → FIXTURE:QUALIFIED
  - 비결정 → FAIL
  - 1 ulp → NUMERIC_ONLY
  - schema·레코드·trace 결함 → FAIL
  - timeout과 crash → FAIL(로그 보존)
  - 재사용 → 거부
  - 승인 없음 → NOT_APPROVED
  - 입력 해시 불일치 → INVALID_RUNTIME
  - 노트북 3개 셀 모두 승인 없이 중단
- **v1.0 시험(16/16)은 보존했다.**
- **NOT_EXECUTED:** 실제 torch 경로(job_wrapper → run_job, parent·canonical 포착)는 이번에도 실행하지 않았다. 첫 승인 실행이 그 경로의 첫 실행이다.
- **알려진 위험:** parent 객체의 tensor가 dict나 속성 밖(예: 튜플 안의 비표준 객체)에 있으면 포착 수가 0이 될 수 있다. 그 경우 validate가 FAIL로 처리하므로 잘못된 자격이 나오지는 않는다. 엔지니어링 수정 후 재실행이 필요하다.

## 4. 실행 (사용자 승인 이후)

- **입력:** Kaggle CPU, R4-1 ZIP(또는 parts), A3 결과 ZIP(선택, 보고용)
- **승인 절차:** 첫 셀에 `APPROVED_BY_USER = "SR-GOLDEN-1 APPROVED"`를 넣는다.
- **실행 범위:** 관측 완료 DEV의 6개 작업만 두 번 실행한다. 신규 환경 시드 0, optimizer.step 0.
- **결과:** `SR_GOLDEN_1_1_RESULTS.zip`에 GOLDEN_REPLAY_RESULT.json, 작업별 로그와 배열이 들어간다.
- **비용:** 1 CPU시간 미만(추정. LEVEL 작업 실측 시간 기록 없음).
