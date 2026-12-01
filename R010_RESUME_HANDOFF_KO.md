# R010 이어받기 (NOUS-JEPA-FOUNDATION-010, 독립 DEV)

- 작업 공간 `C:\Users\Home1\NOUS_R010\repo`, 브랜치 `research/nous-jepa-f010-integrated-learning` (R009 `5df72de` 에서 분기).
- 코어: `code/rkl/` (RKL-0, Representation–Knowledge Loop; 세계·평가자 import 금지, P0 정적 검사). 실행기: `code/scripts_r010/`.
- 실행: `cd code && PYTHONUTF8=1 python scripts_r010/runner10.py <exp> --workers 8 --exp-budget-h <계약 줄>` (끝난 job 건너뜀).
  탐색·분석은 `scripts_r010/meter10.py LABEL -- python ...` 로 계측. 모든 CPU 는 `runs_r010/CPU_LEDGER.jsonl` (실패·중단 포함).
- 예산: 총 30 CPU-h, job 당 20 CPU-분 (soft cap 0.92 상태 보존, hard kill). 실험별 줄: `registry_r010/EXECUTION_CONTRACT_R010.json`.
- gradient: `registry_r010/GRADIENT_PATH_REGISTRATION_R010.json` 등록됨, **사용자 별도 승인 전 실행 금지**.
- 시드: 975001–977999 (충돌 검사 PASS). 블록은 `SEED_ALLOCATION_R010.json`.
- 상태: `R010_EXECUTION_STATE.json`. 설계 변경: `registry_r010/R010_DESIGN_LOG.json`.

## 종료 상태 (2026-12-01)

- R010 종료 DEV. 요약 `NOUS_JEPA_R010_00_EXECUTIVE_SUMMARY_KO.md`, 판정 `R010_HYPOTHESES_AND_VERDICTS.json`, 비용 `analysis_r010/COST.json`.
- 원자료 zip·번들: Drive `Claude outputs/FOUNDATION_010_INTEGRATED_LEARNING/R010_FINAL_*`.
- 운영 교훈: 실행기 부모만 죽이지 말 것(정지 파일 사용), 실행 중 코드 편집 금지(스냅샷 실행), 단일 루트 탐색은 꼬리를 과소평가.
- 다음: R011 (05 문서) — 승인 전 시작 금지.
