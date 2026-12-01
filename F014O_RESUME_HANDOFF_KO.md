# F014-O 인계

- 작업 공간 `C:\Users\Home1\NOUS_F014_TRACK_O\repo` (PR003 로컬 클론, core.autocrlf=false, gc.auto=0), 브랜치 `research/nous-jepa-f014-learner-cell` (기준 2c41a06). 작업 트리의 `code/scripts_r0*`, `preresearch_003_opus/` 등 다수 파일은 CRLF 체크아웃 잡음 (내용 동일) — 커밋하지 않는다.
- Core `code/lcn0/` (cells, fitting, learner, kcjepa, messages) — 평가 코드를 import 하지 않음. 실험·평가 `code/scripts_f014o/` (worlds_f014o / worlds_ow / worlds_s3 / worlds_s4 = EVALUATOR_ONLY, chainf, exp_s1m/s1r/s1n/s1t/s1ff/s2/s3/s4, exp_dev, analyze_s1, analyze_s234, p0_f014o, seed_check_f014o, linecheck, budgetf/runnerf/jobexecf).
- 등록 `registry_f014o/` (시드·예산·계약·gradient 경로·S1–S4 사전 등록·설계 기록 D-01..D-12·P0·R013 매니페스트). 원시 결과 `runs_f014o/` (gitignore; Drive 에 zip), 분석 `analysis_f014o/`.
- 재현:
  - `cd code && PYTHONUTF8=1 python scripts_f014o/runnerf.py s1m --workers 12 --cap 300` (s1r, s1n, s1t, s1ff, s2, s3, s4 동일; 끝난 작업은 건너뜀)
  - `python scripts_f014o/analyze_s1.py && python scripts_f014o/analyze_s234.py`
  - `python scripts_f014o/p0_f014o.py` (P0), `python scripts_f014o/seed_check_f014o.py OUT.json`
- RKL-3 비교는 `C:\Users\Home1\NOUS_R013\repo\runs_r013` 을 읽기 전용으로 사용.
- 다음: 05 문서 §3 F015-O 제안 (진단 = 세포 간 완화 탐색, 개입 정체성, 개방 φ 세계, KC-JEPA 다방향) — 별도 승인 전 시작 금지. gradient G-PR3-1/2 는 승인 대기.
