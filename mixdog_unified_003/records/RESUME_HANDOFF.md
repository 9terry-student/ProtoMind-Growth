# UFR-003 (NOUS-RKC) 재개 인계

권위 있는 상태는 `records/EXECUTION_STATE.json`이다. 이 문서는 그 요약과 재개 절차다.

## 현재 위치

- 브랜치 `research/nous-jepa-mixdog-unified-003`, 원격 푸시 완료 커밋은 `EXECUTION_STATE.json`의 `last_pushed_commit`.
- 신규 optimizer step 0. G-MIXDOG-04는 `NOT_SUBMITTED_REDESIGN_REQUIRED`(잠금)이며 실행 금지. 재설계 요구사항은 `docs/05_G_MIXDOG_04_ASSESSMENT_AND_REDESIGN_KO.md`.
- 로컬 `.git`에는 과거 이력 객체 134개가 누락돼 있다(세션 이전부터 존재). 로컬에서 `gc`/`repack`/`prune`을 실행하지 말 것. 커밋은 `git -c maintenance.auto=false commit ...`. 원격 클론은 `fsck` 정상.
- 셸 도구가 `pwsh` 시작 시간 초과로 실패하면 보조 터미널(cwd 저장소)을 쓴다.

## 단계

| 단계 | 상태 | 근거 |
|---|---|---|
| RUN-A (U3-H1..H10, 원설계) | 완료, 6/10 SUPPORTED | 코드 `1ece850`, 결과 `records/UFR003_NONGRAD_RESULTS.json` |
| Phase B 구현·사전등록 (D-006) | 완료 | `6ad0e51` |
| Phase B 2차 사전 감사 반영 (D-007) | 완료, 동결 커밋 | `b1dd12c`, `DESIGN_LOG.md` D-007 |
| Phase B DEV (U3B-H1..H13, 시드 999601–999774) | 완료(1회), 3/13 SUPPORTED(H6, H11, H12) | `records/UFR003_PHASE_B_RESULTS.json`, 0.159544 CPU-h |
| 사후 독립 감사 | 완료, 판정 무효화 결함 없음 | `docs/04`, `DESIGN_LOG.md` D-008 |
| `HYPOTHESES_AND_VERDICTS`, docs/00·02(P7)·04 | 완료, 최종 수학·문서 검토 PASS | `DESIGN_LOG.md` D-009 |
| SHA256SUMS, 최종 커밋, Drive FINAL·원격 매니페스트 | 완료 | 최종 패키지 `7290813`. 원격 새 클론 35/35, Drive 매니페스트 재조회 일치. 상세는 `EXECUTION_STATE.json`의 `final_package` |

UFR-003 비경사 범위는 완료됐다. 다음 연구는 `docs/04` §6 후보를 새 시드로 사전등록해 시작한다. G-MIXDOG-04는 잠금 상태이며, 실행하려면 G-04R 재설계와 사용자 승인이 필요하다.

## 무결성 확인

`records/SHA256SUMS.txt`는 `mixdog_unified_003/` 아래 모든 파일의 git blob(LF) 해시를 담는다. 제외 대상은 자기 자신과, 계속 갱신되는 상태 기록 두 개(`records/EXECUTION_STATE.json`, `records/RESUME_HANDOFF.md`)다. 로컬 작업 트리는 `core.autocrlf` 때문에 CRLF일 수 있으므로, `git clone -c core.autocrlf=false`로 받은 사본에서 확인한다.

## 다음 연구 후보

`docs/04` §6에 있다. 모두 사후 탐색이며, 새 시드로 별도 사전등록하기 전에는 실행하지 않는다.

## 재개 절차

1. `git -C C:/Users/Home1/NOUS_MIXDOG_UNIFIED_001/repo status --short --branch`로 작업 트리를 확인한다.
2. `EXECUTION_STATE.json`의 `phase`, `in_progress`, `pending`을 확인한다.
3. `python -m pytest mixdog_unified_003/tests -q -p no:cacheprovider`로 계약 테스트를 확인한다.
4. `records/UFR003_NONGRAD_RESULTS.json`(RUN-A)과 `records/UFR003_PHASE_B_RESULTS.json`(Phase B)은 이미 있으면 다시 실행하지 않는다. 스위트는 기존 결과 덮어쓰기를 거부한다.
5. Phase B DEV는 이미 실행됐다. 다시 실행하지 않는다(재현 확인이 필요하면 `b1dd12c`에서 결과를 스크래치 경로로 따로 쓴다).

## 이미 확인된 사실

- 원설계 통합 루프는 비보고용 스모크에서 학습기를 한 번도 합성하지 않았다. 원인은 결손 게이트의 증인 함수군(2차+RBF)이 `(|c1|-E|c1|)c2`류 잔차와 직교하는 것, 그리고 분산 기준 Hankel PCA 상태가 예측 상태를 잃는 것이다.
- U3-5 세계(분할당 n=176)는 오라클 방향으로도 인증이 불안정하다. n=512에서는 오라클 6/6, 지식 조건부 RFM 방향 5/6 인증(비보고용 시드 999841-999846, 스크래치 진단).
- 위 진단은 사전등록 기준을 바꾸지 않는다. 재설계는 Phase B로 새 시드에 별도 사전등록한다.
