# R007 재개 인수인계 (완료 — 2026-11-30)

연구 ID NOUS-JEPA-FOUNDATION-007 (KC-LOOM-D, 지식 형성 가치). 독립 DEV 연구 · 공식 브랜치 병합 없음 · 확증 실험 없음.

## 위치

- 작업 저장소: `C:\Users\Home1\NOUS_R007\repo` (부분 clone), 브랜치 `research/nous-jepa-f007-knowledge-formation` (기반 R006 `46afebd`)
- 원시 결과: `repo/runs_r007/<EXP>/*.json` (git 제외). P1 탐색(판정 미사용): `repo/runs_r007/P1/`, `C:\Users\Home1\NOUS_R007\runs_r007\P1_diag*/`
- 등록부: `registry_r007/` (덮어쓰지 않음; 정정은 `*_ERRATUM.json`, 설계 변경은 `R007_DESIGN_LOG.json` 추가 전용, 효력 시각 = 처음 포함된 커밋)
- Drive: `G:\내 드라이브\Claude outputs\FOUNDATION_007_KNOWLEDGE_FORMATION\` (최종 묶음 `R007_FINAL_<UTC>/`)

## 실행

```bash
cd repo/code; export PYTHONUTF8=1
python scripts_r007/run_jobs.py e4 --workers 12      # 등록 실험 (완료 job 건너뜀)
python scripts_r007/run_p1.py e2a                    # P1 탐색 (957101-957499)
python scripts_r007/analyze_r007.py E1               # -> analysis_r007/R007_ANALYSIS.json
../queue_r007.sh e2b e3 e6                           # 순차 대기열 (로그 q_r007_<exp>.log)
```

## 상태와 다음 행동

`R007_EXECUTION_STATE.json`이 기준이다.

- 등록 실험 E1–E7과 GC가 모두 끝났다 (675/675, 실패 0, CPU 46시간).
- 집계는 `analysis_r007/`, 판정은 `R007_HYPOTHESES_AND_VERDICTS.json`(H7-1 ~ H7-23), 문서는 R007-00 ~ 06에 있다.
- 다시 만들기:
  ```bash
  python scripts_r007/analyze_r007.py
  python scripts_r007/analyze_r007.py LINEAGE
  python scripts_r007/build_verdicts_r007.py
  python scripts_r007/package_r007.py OUT   # OUT은 새 경로, 커밋된 깨끗한 트리 필요
  ```
- 다음 연구(R008) 제안은 R007-06 §5에 있다. 승인 전이므로 실행하지 않았다.
