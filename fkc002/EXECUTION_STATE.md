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
| 판정 스크립트 | `analysis/verdicts.py`, `analysis/tables.py`. 결과 열람 전 커밋(`bbc7054` → `a84c737` → `b57c28b` → `2995f44` → `eb94577`, 모두 push 확인). 맹검 검토 3회의 지적을 모두 반영. 마지막 수정(`2995f44`, H6 해석 순서)은 E2 결과 전 재검토 **PASS**(결과 파일 미열람) |
| E1 | 완료: 135/135, 실패 0, 4.48 CPU시간. 판정 H1·H2·H3 SUPPORT, H4(E1) 모순 0, H9 기술 |
| E3 | 완료: 84/84, 실패 0, 1.94 CPU시간. H6a NOT_SUPPORTED, H6b SUPPORT |
| E4 | 완료: 12/12, 실패 0, 0.28 CPU시간. H7 SQUAG SUPPORT, MURSKII 예측 방향 3/3 [탐색적 라벨] |
| E5 | 완료: 45/45, 실패 0, 0.38 CPU시간. H8 재사용 NOT_SUPPORTED, H8 통제 NOT_SUPPORTED |
| E2 | 완료: 105/105, 실패 0, 2.43 CPU시간. H5a SUPPORT, H5b NOT_SUPPORTED |
| 종합 판정 | `verdicts all`: H1·H2·H3·H4·H5a·H6b·H7(SQUAG) SUPPORT; H5b·H6a·H8(재사용)·H8(통제) NOT_SUPPORTED; H9 기술. 라벨 용어 불일치는 docs/05 C3 |
| 문서 | docs/04(1–7절), docs/05(C3, 비용), docs/06 작성. 결과 문서 독립 검토: 1차 FAIL(해석 과장 9건과 수치 오류), 2차 FAIL(3건). 모두 수용해 수정했고 2차 지적은 Lead가 직접 수정·확인 |
| 보존 | GitHub: 커밋 `17298f7`(결과·문서·`fkc002/results/`·`fkc002/SHA256SUMS`) push, 원격 해시 일치. Drive(사용자 승인 2026-12-04): `G:\내 드라이브\Claude outputs\PROTOMIND_FKC_002`에 FKC-001 형식(문서, 등록, 결과, `archives/code_fkc002_17298f7.zip`, `archives/raw_runs_fkc002.zip`, `MANIFEST_SHA256.txt`) 23개 파일. 원본 대비 불일치 0, 원자료 zip 472/472 항목·무결성 검사 통과, 다시 읽은 23개 파일 모두 매니페스트와 일치. 검증은 동기화 폴더에서 한 것이며, 클라우드 업로드 완료는 이 환경의 Drive 도구로 확인할 수 없었음(Drive 웹에서 확인 필요) |
| R1 [탐색적] | 완료: 27/27, 실패 0, 1.894 CPU시간. R1a–c SUPPORT, R1d PARTIAL. 실행 전 파일 해시 6건 일치. 공식 H1–H9는 그대로. 수정본의 독립 재검토는 사용량 한도로 중단 |
| 다음 단계 | 시작하지 않음. 제안은 docs/06 7절, 새 연구는 사용자 승인 필요 |

확증 종료 시 총 CPU 약 11.8시간, R1까지 약 13.8시간. 상한 20시간.

결함 수정 이전 코드로 만든 개발 결과(`smoke1–5`, `pipeline_dev.txt`, `pipeline_dev_v2.txt`, `probe_z3.txt`, `e2e_dev/`)는 보존하지만 다시 해석하지 않음.

CPU 세부와 실험별 중단 규칙 확인 값은 docs/05 5절.
