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
| Phase B 2차 사전 감사 반영 (D-007) | 완료, 동결 커밋 | `DESIGN_LOG.md` D-007 |
| Phase B DEV (U3B-H1..H13, 시드 999601–999774) | 미실행 | 결과 파일 `records/UFR003_PHASE_B_RESULTS.json` 없음 |
| 사후 감사, `HYPOTHESES_AND_VERDICTS`, docs/00·04, SHA256SUMS, Drive FINAL | 미완료 | |

## 재개 절차

1. `git -C C:/Users/Home1/NOUS_MIXDOG_UNIFIED_001/repo status --short --branch`로 작업 트리를 확인한다.
2. `EXECUTION_STATE.json`의 `phase`, `in_progress`, `pending`을 확인한다.
3. `python -m pytest mixdog_unified_003/tests -q -p no:cacheprovider`로 계약 테스트를 확인한다.
4. `records/UFR003_NONGRAD_RESULTS.json`(RUN-A)과 `records/UFR003_PHASE_B_RESULTS.json`(Phase B)은 이미 있으면 다시 실행하지 않는다. 스위트는 기존 결과 덮어쓰기를 거부한다.
5. Phase B DEV가 미실행이면 D-007 동결 커밋 이후 코드에서 `$env:OMP_NUM_THREADS=4; python mixdog_unified_003/experiments/run_ufr003_nongrad_suite.py`를 한 번 실행한다(예상 수 분, 약 0.2 CPU-h 이하).

## 이미 확인된 사실

- 원설계 통합 루프는 비보고용 스모크에서 학습기를 한 번도 합성하지 않았다. 원인은 결손 게이트의 증인 함수군(2차+RBF)이 `(|c1|-E|c1|)c2`류 잔차와 직교하는 것, 그리고 분산 기준 Hankel PCA 상태가 예측 상태를 잃는 것이다.
- U3-5 세계(분할당 n=176)는 오라클 방향으로도 인증이 불안정하다. n=512에서는 오라클 6/6, 지식 조건부 RFM 방향 5/6 인증(비보고용 시드 999841-999846, 스크래치 진단).
- 위 진단은 사전등록 기준을 바꾸지 않는다. 재설계는 Phase B로 새 시드에 별도 사전등록한다.
