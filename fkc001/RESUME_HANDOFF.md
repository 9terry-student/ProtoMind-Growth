# FKC-001 RESUME HANDOFF

- 브랜치: `research/protomind-fkc-001-knowledge-genesis` (repo `C:\Users\Home1\PROTOMIND_FKC_001\repo`, origin ProtoMind-Growth)
- 사전 등록 커밋: 94d7f44 (`fkc001/registry/FKC001_PREREGISTRATION.json`)
- 원시 결과: `runs_fkc001/` (gitignore). 실험마다 `EXECUTION_STATE_<exp>.json`, 로그 `log_<exp>.txt`, 체인 로그 `chain.log`.
- 실행 체인: e1 → e3 → e4 → e2 (12 workers). 이미 끝난 작업은 runner가 건너뜀. 같은 명령을 다시 실행하면 이어서 진행함.
  ```
  cd C:\Users\Home1\PROTOMIND_FKC_001\repo
  PYTHONUTF8=1 python -m fkc001.experiments.runner e2 --workers 12
  ```
- 분석: `python -m fkc001.analysis.analyze` → `python -m fkc001.analysis.tables` → `fkc001/results/{analysis.json,TABLES.md}`
- 문서: `fkc001/docs/01..06` (한국어)
- Drive 목적지: `G:\내 드라이브\Claude outputs\PROTOMIND_FKC_001` (sha256 manifest + 검증)
- 상태: 모든 실험 완료. EXECUTION_STATE.md 참조. 다음 단계 FKC-002는 제안만 함(docs/06 §5).
