# FKC-002 RESUME HANDOFF

- 저장소: `C:\Users\Home1\PROTOMIND_FKC_002\repo` (FKC-001 저장소의 로컬 클론, origin = ProtoMind-Growth). 브랜치 `research/protomind-fkc-002-knowledge-compounding`, 기준 커밋 7c50416 (FKC-001 최종).
- FKC-001 원시 결과는 `C:\Users\Home1\PROTOMIND_FKC_001\repo\runs_fkc001` (Phase 0과 E1 기준선 비교가 읽음, 환경변수 `FKC1_RUNS`).
- 실행 (저장소 루트에서, `PYTHONPATH`=저장소 루트, `PYTHONUTF8=1`):
  ```
  python -m fkc002.tests.test_completion
  python -m fkc002.tests.test_agent
  python -m fkc002.tests.test_assess
  python -m fkc002.tests.test_experiments
  python -m fkc002.experiments.runner e1 --workers 8
  python -m fkc002.experiments.runner e3 --workers 8   # E1 스냅숏 필요
  python -m fkc002.experiments.runner e4 --workers 8
  python -m fkc002.experiments.runner e5 --workers 8
  python -m fkc002.experiments.runner e2 --workers 8
  ```
  끝난 작업은 건너뛰므로 같은 명령으로 이어서 실행됨. 상태: `runs_fkc002/EXECUTION_STATE_<exp>.json`. 각 실험 시작 전 사전 등록 `compute.stop_rule`(누적 실측 CPU + 1.3 × 추정 ≤ 20시간)을 확인할 것.
- 개발 점검: `python -m fkc002.tests.e2e_dev <폴더>` (모든 실험의 작업 경로를 작은 예산으로 실행), `python -m fkc002.tests.cost_probe WORLD COND BUDGET`.
- 이 머신에서는 도구 셸(pwsh) 시작이 자주 실패해 보조 터미널로 실행했음.
- 판정과 표: `python -m fkc002.analysis.verdicts all`, `python -m fkc002.analysis.tables all runs_fkc002\analysis\TABLES_all.md`. 커밋된 사본은 `fkc002/results/`, 해시는 `fkc002/SHA256SUMS`(원자료 `runs_fkc002/` 포함, 원자료 자체는 git 제외).
- 확증 실험 5개와 판정은 모두 끝났음. 현재 상태는 `fkc002/EXECUTION_STATE.md`, 결론과 다음 단계 제안은 `fkc002/docs/06`.
- 별도 탐색적 후속 R1도 완료했다. `python -m fkc002.experiments.runner r1 --workers 8`, `python -m fkc002.analysis.followup_r1`로 재현한다(E1 비교군 필요). 기준 `fkc002/registry/FKC002_FOLLOWUP_R1.json`, 실행 전 고정 해시 `runs_fkc002/R1_PRE_RUN_SHA256SUMS`, 상태 `runs_fkc002/EXECUTION_STATE_r1.json`. H1–H9 집계에는 넣지 않는다. Drive의 `r1/FKC002_R1.zip`은 기준 커밋 `ad9faae`에 적용할 변경 파일과 R1 원자료를 담으며, 확증 패키지는 그대로 둔다.
- 문서: `fkc002/docs/01..06` (한국어). 사전 등록: `fkc002/registry/FKC002_PREREGISTRATION.json`.
