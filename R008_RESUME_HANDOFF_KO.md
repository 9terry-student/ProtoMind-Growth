# R008 재개 인수인계 (진행 중 — 계속 갱신)

연구 ID NOUS-JEPA-FOUNDATION-008 (KC-LOOM-G, 생성적 지식 신용 GKC). 독립 DEV 연구. 공식 브랜치 병합과 확증 실험은 하지 않는다.

## 위치

- 작업 저장소: `C:\Users\Home1\NOUS_R008\repo`
  - 브랜치 `research/nous-jepa-f008-generative-knowledge`, 기반 R007 `e941718`
- 새 코드
  - `code/kcg/`: Core는 gcore·inquiry·ttrees, 평가자 쪽은 worlds8·life
  - `code/scripts_r008/`: exp_e1 ~ e8, run_jobs, p0, design_log
- 원시 결과: `repo/runs_r008/<EXP>/` (git 제외, 패키징 때 zip)
- 등록부: `registry_r008/`
  - 기존 파일은 덮어쓰지 않는다.
  - 설계 변경은 `R008_DESIGN_LOG.json`에 추가만 한다.
- 읽기 전용 참조
  - ASTRA R41 동결 소스: `C:\Users\Home1\NOUS_R007\ref\astra_r41`
  - OMEGA v4.2: `C:\Users\Home1\NOUS_R005\ref\omega_v42`
- Drive: `G:\내 드라이브\Claude outputs\FOUNDATION_008_GENERATIVE_KNOWLEDGE\`

## 실행

```bash
cd repo/code; export PYTHONUTF8=1
python scripts_r008/run_jobs.py e2 --workers 14      # 등록 실험 하나 (완료된 job은 건너뜀)
python scripts_r008/p0_r008.py ../runs_r008/P0/P0_R008_checks.json
W=14 ../queue_r008.sh e4m e2 e3 e5 e1d e1 e6 e7 e4 e8   # 순차 대기열, 로그 q_r008_<exp>.log
```

실행 순서 제약:
- e1은 e1d(driver)가 끝난 뒤에 돌린다.
- e4의 b 부분은 e4m(K2 메타학습)의 결과 상태를 쓴다.

## 상태와 다음 행동

현재 상태는 `R008_EXECUTION_STATE.json`을 따른다.

## 종료 상태 (2026-11-30)

- 모든 등록 실행 완료 (E1–E8, 735 job, 44.7 CPU-h).
- 분석: `analysis_r008/R008_ANALYSIS.json`, `R008_LINEAGE_RECORDS.json`
- 판정: `R008_HYPOTHESES_AND_VERDICTS.json`
- 문서: 00–06
- 재생성 명령:

```bash
cd repo/code; export PYTHONUTF8=1
python scripts_r008/analyze_r008.py && python scripts_r008/build_verdicts_r008.py && python scripts_r008/lineage_r008.py
python scripts_r008/package_r008.py "<새 출력 폴더>"
```

- R009는 제안만 했다 (06 문서 §3). 새 승인 없이 시작하지 않는다.
