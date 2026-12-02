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
- **GitHub**: `915b0ef3e4bdadc9feb89dd7e62f1fa22cb9a156`를 push했고 `ls-remote`가 일치했다. 이전 커밋은 동결 `ebd622b`와 DEV 결과 `dd66660`이다. 이 기록을 담은 후속 커밋은 커밋 로그로 확인한다.
- **Drive 로컬 미러(동기화 폴더) 검증**:
  - `FINAL/P1ST002_LCJEPA_NGV_FINAL_915b0ef/`: 99파일, SHA256SUMS 불일치 0.
  - `FINAL/P1ST002_LCJEPA_NGV_FINAL_915b0ef.zip`: 1,637,327 B, SHA-256 `842bd32a35be10973c434f7ab11b8fd12f733270bce7c46d77f9c6885aa5fcc4`, 99항목 SHA 일치.
  - `INTERIM_SNAPSHOTS/P1ST002_PREREG_FREEZE_ebd622b.zip`: SHA-256 `d5197faef8f7966492af61b430e8b080cc4fadd33c6dc352077ff08a0b725274`. `git archive` 산출물이며, 64항목 모두 CRLF를 LF로 정규화하면 `ebd622b` blob과 일치한다.
  - `INTERIM_SNAPSHOTS/P1ST002_LCJEPA_NGV_DEVRESULTS_dd66660(.zip)`: SHA-256 `900e00cdaa3a48c78ab6839b3dd9f69fe8946d98f073f6880dc623f79e6528bd`. ZIP 내부 폴더명은 `..._FINAL_dd66660`이다. 보고서 문장 위치 수정으로 `915b0ef`가 대체했다.
- **Drive 원격(API) 업로드·재읽기**: 계정 `qazwdx2929@gmail.com`, 폴더 `1sw7zjAhl20UvIJ8Bs4uDtTaSG2pQish6`.
  - `P1ST-002_FINAL_915b0ef_MANIFEST.json`: fileId `1Shd80OAqojJqURIwNW25nGRefJwXgIcS`.
  - `P1ST-002_FINAL_915b0ef_04_FINAL_REPORT_KO.md`: fileId `1FbWKJycQCazCvV6uciPjHOKAnL-lW7wS`. 로컬 원본 SHA-256은 `f9e509e0…`이다.
  - 재읽기 내용은 전송본과 일치했다(전 절 확인). 원격 사본의 바이트 해시는 계산하지 않았다.
  - ZIP 같은 바이너리는 API 도구로 올릴 수 없으므로 Drive 동기화 폴더(로컬 미러)로만 보존했고, 원격 존재는 이 도구로 확인하지 못했다.
- Drive 최종 스냅샷(`915b0ef`)에는 이 인계 절과 `EXECUTION_STATE`의 보존 결과 갱신이 들어 있지 않다. 그 내용은 후속 기록 커밋에 있다.
- **`SHA256SUMS.txt`의 기준**: Windows 작업 트리 바이트이며, Drive 미러·ZIP과 같은 바이트다. 결과 JSON과 `__init__.py` 72개는 CRLF로 기록되어 있다. 저장소는 `core.autocrlf=true`라서 Git blob은 LF로 정규화된다. 따라서 Git 체크아웃은 줄바꿈 설정에 따라 이 파일들의 SHA가 달라질 수 있다. GitHub 사본의 무결성은 커밋 해시로 확인한다.

## 에이전트 기록
- `p1st002-harness`, `p1st002-g06-locked`, `p1st002-math-review`, `p1st002-prefreeze-audit`, `p1st002-g06-audit`, `p1st002-post-audit`: 모두 완료. 감사 요지는 `records/AUDIT_RECORDS.md`에 있다.
