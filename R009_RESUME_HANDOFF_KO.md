# R009 이어받기 (NOUS-JEPA-FOUNDATION-009)

- 작업 공간: `C:\Users\Home1\NOUS_R009\repo`, 브랜치 `research/nous-jepa-f009-nextgen` (R008 `f96dd4e`에서 분기).
- 선행 자산: R008 `f96dd4e` (이 브랜치에 그대로 포함), 선행 연구 개정 1 `7de72e4` (`preresearch` 브랜치. 필요한 코드는 출처를 적고 복사).
- 상태: `R009_EXECUTION_STATE.json`. 가설 사전 등록: `registry_r009/HYPOTHESES_PREREGISTERED_R009.json`. 시드: `registry_r009/SEED_ALLOCATION_R009.json`.
- 코어: `code/cps/core0.py` (CPS-0, 기울기 없음, 세계 import 금지). 실행기: `code/scripts_r009/*.py`. 원자료: `runs_r009/` (gitignore, Drive zip).
- 실행: `cd code && PYTHONUTF8=1 python scripts_r009/x20.py --workers 10` (끝난 job은 건너뜀).
- 경계: R008 코드 수정 금지 (읽기 전용 import). 신규 기울기 실행 금지 (승인 필요). 평가자 정보 (`true_structures`, `structure_match`)는 실행기에서만 쓴다.

## 종료 상태 (2026-12-01)

- R009 종료 DEV. 요약 `NOUS_JEPA_R009_00_EXECUTIVE_SUMMARY_KO.md`, 판정 `R009_HYPOTHESES_AND_VERDICTS.json`.
- 완료: X2-0 240/240, X2-1 440/480 (8 검열, shuf 32 실패), X1 48/48, X3 40/40. H9-7~H9-12 미실행(이월).
- 원자료 zip 은 Drive `FOUNDATION_009_NEXT_GENERATION/R009_FINAL_*`.
- 다음: R010 (05 문서) — 승인 전 시작 금지. 장시간 실행에는 job 별 CPU 상한 필수 (F9-07/08).
