# R007 재개 인수인계 (진행 중 — 계속 갱신)

연구 ID NOUS-JEPA-FOUNDATION-007 (KC-LOOM-D, 지식 형성 가치). 독립 DEV 연구 · 공식 브랜치 병합 없음 · 확증 실험 없음.

## 위치

- 작업 저장소: `C:\Users\Home1\NOUS_R007\repo` (부분 clone), 브랜치 `research/nous-jepa-f007-knowledge-formation` (기반 R006 `46afebd`)
- 원시 결과: `repo/runs_r007/<EXP>/*.json` (git 제외). P1 탐색(판정 미사용): `repo/runs_r007/P1/`, `C:\Users\Home1\NOUS_R007\runs_r007\P1_diag*/`
- 등록부: `registry_r007/` (덮어쓰지 않음; 정정은 `*_ERRATUM.json`, 설계 변경은 `R007_DESIGN_LOG.json` 추가 전용, 효력 시각 = 처음 포함된 커밋)
- Drive: `G:\내 드라이브\Claude outputs\FOUNDATION_007_KNOWLEDGE_FORMATION\` (패키징 단계에서 생성)

## 실행

```bash
cd repo/code; export PYTHONUTF8=1
python scripts_r007/run_jobs.py e4 --workers 12      # 등록 실험 (완료 job 건너뜀)
python scripts_r007/run_p1.py e2a                    # P1 탐색 (957101-957499)
python scripts_r007/analyze_r007.py E1               # -> analysis_r007/R007_ANALYSIS.json
../queue_r007.sh e2b e3 e6                           # 순차 대기열 (로그 q_r007_<exp>.log)
```

## 상태와 다음 행동

`R007_EXECUTION_STATE.json`이 기준이다 (실험별 상태, 결과 요약, 다음 행동).
