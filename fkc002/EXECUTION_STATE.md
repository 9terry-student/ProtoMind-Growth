# FKC-002 EXECUTION STATE

| 단계 | 상태 |
|---|---|
| FKC-001 점검, 문헌 조사 | 완료 (docs/01) |
| 완비화 엔진 + 정확성 시험 | 완료 (`fkc002/tests/test_completion.py` 통과) |
| Phase 0 기제 진단 [탐색적] | 완료 (docs/02, `runs_fkc002/phase0/`) |
| 에이전트·평가기·실험 코드 | 구현 완료 |
| 독립 검토 1차 (코드, 수학) | 둘 다 FAIL: 완비화 인증서 건전성 위반(공정성·입력 보존·자명화), 에이전트·평가기 결함. 수정 |
| Phase 0 A·B 재실행 (1차 수정 엔진) | 완료: COMPLETE 8건 모두 재현, PC 동일 (`runs_fkc002/phase0_v2/`) |
| 독립 검토 2차 | 둘 다 FAIL: 구버전 인증서 복원, 압축의 비모형 인증, 재발견의 미래 정의 사용, 표본 streak 무효화 누락, 구형 브리지, 라이브러리 예산. 수정 + Lead 추가 결함(이전 절차의 seen 정규형) |
| 독립 검토 3차 | 코드 FAIL 3건(재발견 시계 재설정, E3/E4 pc_before 대상, 슬라이스 내부 seen) → 수정 후 **PASS**. 수학 FAIL 4건(문서·등록 과장) → 수정 후 **PASS** |
| 회귀 테스트 | 22건 통과 (`tests/test_completion.py`, `test_agent.py`, `test_assess.py`, `test_experiments.py`). 2·3차 결함 테스트 10건은 수정을 되돌리면 모두 실패함(돌연변이 검사) |
| 개발 실행 (2차 이후 코드) | `smoke6.txt`, `pipeline_dev_v3.txt`, `e2e_dev2/` (E1→E3→E4→E5→E2 작업 경로 14건 성공), `cost_probe_*.txt` (120초 비용 측정) |
| 사전 등록 | 고정: 커밋 `1efb492` (사용자 승인, `origin/research/protomind-fkc-002-knowledge-compounding`에 push, 원격 해시 확인) |
| 판정 스크립트 | `analysis/verdicts.py`, 결과 열람 전 커밋 `bbc7054` (push 확인). 맹검 독립 검토 진행 중 |
| E1 | 실행 중 (2026-12-04 11:23 시작, 8 작업자, `runs_fkc002/e1_log.txt`, 상태 `runs_fkc002/EXECUTION_STATE_e1.json`) |
| E3 → E4 → E5 → E2 | 시작 전 (각 실험 시작 전 `compute.stop_rule` 확인) |
| 분석·판정·보존 | 시작 전 |

결함 수정 이전 코드로 만든 개발 결과(`smoke1–5`, `pipeline_dev.txt`, `pipeline_dev_v2.txt`, `probe_z3.txt`, `e2e_dev/`)는 보존하지만 다시 해석하지 않음.

CPU: 등록 전 약 2.2 CPU시간(추정: 이전 1.4 + 스모크·파이프라인 2회 약 0.15 + 테스트·돌연변이 약 0.1 + e2e 2회 약 0.06 + 비용 측정 0.16 + 검토자 실행분 추정 0.3). 상한 20 CPU시간, 실험별 추정과 중단 규칙은 사전 등록 `compute`.
