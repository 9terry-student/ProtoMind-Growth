# P1ST-002 재개 인계 (`RESUME_HANDOFF`)

## 재개 시 먼저 확인할 것
1. `git -C C:/Users/Home1/NOUS_MIXDOG_UNIFIED_001/repo status --short --branch`: 브랜치 `research/nous-jepa-phase1-single-tool-002`.
2. `records/EXECUTION_STATE.md`의 단계 표. 오래된 상태일 수 있으므로 실제 파일과 커밋으로 다시 확인한다.
3. `git diff --quiet 234d1f5 -- mixdog_phase1_single_tool`: P1ST-001 불변 확인.

## 완료된 것 (재실행 금지)
- DEV `2200201–2200224`는 1회 실행이 끝났다. 러너가 재실행을 거부한다. 보고 시드를 다시 쓰지 않는다.
- 판정: 7/9 SUPPORTED. 원본은 결과 JSON의 `adjudication`, 해석은 `records/HYPOTHESES_AND_VERDICTS.md`에 있다.

## 사용자 결정 대기
- `G-MIXDOG-06` 연구 방향 유지 여부(`docs/05` §7, `docs/04` §8). 승인 전에는 gradient 실행 0을 유지한다. 방향이 승인되더라도 실행 패키지(§6 7항목)를 완성하고 감사한 뒤 실측 예산과 함께 실행 승인을 따로 요청한다.

## 다음 연구 후보 (승인 불필요, 비경사)
- D-017: 기하 단계를 항등 시작 정제로 단순화하고, 코사이클은 닫힌 형식 경로와 진단으로 둔다. 비식별 진단 시 후퇴 규칙을 넣는다. 새 시드 범위와 새 사전등록으로만 평가한다.
- 미해결 문제 1(반증 해상도·능동적 경험 수집), 3($r>1$), 7(비식별 후퇴 규칙).

## 보존 위치
- GitHub: `https://github.com/9terry-student/ProtoMind-Growth`, 브랜치 `research/nous-jepa-phase1-single-tool-002`
- Drive 로컬 미러: `G:\내 드라이브\Claude outputs\MIXDOG\NOUS_JEPA_PHASE1_SINGLE_TOOL_002\`
- Drive 원격: 계정 `qazwdx2929@gmail.com`, 폴더 `1sw7zjAhl20UvIJ8Bs4uDtTaSG2pQish6`
- 보존 검증 결과(커밋 해시, `ls-remote`, ZIP SHA-256, 원격 fileId)는 보존 완료 후 이 절에 추가한다.
- **`SHA256SUMS.txt`의 기준**: Windows 작업 트리 바이트이며, Drive 미러·ZIP과 같은 바이트다. 결과 JSON과 `__init__.py` 72개는 CRLF로 기록되어 있다. 저장소는 `core.autocrlf=true`라서 Git blob은 LF로 정규화된다. 따라서 Git 체크아웃은 줄바꿈 설정에 따라 이 파일들의 SHA가 달라질 수 있다. GitHub 사본의 무결성은 커밋 해시로 확인한다.

## 에이전트 기록
- `p1st002-harness`, `p1st002-g06-locked`, `p1st002-math-review`, `p1st002-prefreeze-audit`, `p1st002-g06-audit`, `p1st002-post-audit`: 모두 완료. 감사 요지는 `records/AUDIT_RECORDS.md`에 있다.
