# R011 재개 인계 (NOUS-JEPA-FOUNDATION-011, 독립 DEV)

## 위치
- 로컬: `C:\Users\Home1\NOUS_R011\repo` (부분 클론), 브랜치 `research/nous-jepa-f011-recursive-representation` (기준 3a92de9).
- Drive: `G:\내 드라이브\Claude outputs\FOUNDATION_011_RECURSIVE_REPRESENTATION\` (WORKING/ 진행 중, 최종 패키지 R011_FINAL_*).
- 체크포인트: `R011_EXECUTION_STATE.json` (`python code/scripts_r011/state_r011.py "메모"` 로 갱신), 설계 변경 `registry_r011/R011_DESIGN_LOG*.json`.

## 실행 규칙 (반드시)
- 모든 실행은 `code/` 에서 `python scripts_r011/runner11.py EXP --workers N --exp-budget-h H` (Git Bash, `PYTHONUTF8=1`).
  자식은 OS Job Object 안에서 실행되므로 실행기를 죽여도 자식이 함께 종료된다 (self-test 확인). 원장 `runs_r011/CPU_LEDGER.jsonl` 은 LAUNCH 예약 + END 기록.
- 정지: `runs_r011/EXP.STOP` 파일 생성 (실행 중 job 은 cap 안에서 끝남).
- 탐침/분석은 `scripts_r011/meter11.py LABEL --cap S -- cmd` 로 원장에 기록.
- 실행 중인 실험은 스냅샷 코드에서 돈다 — 작업 트리 수정은 실행 중 job 에 섞이지 않는다.
- 부하 시 job CPU 가 단독 탐침의 약 2 배 (하이퍼스레드) — 예산 추정은 부하 상태 값으로.
- gradient 경로: 등록만 (`GRADIENT_PATH_REGISTRATION_R011.json`), 별도 사용자 승인 없이는 실행 금지.

## 실험 (seed 978001–980999, 충돌 검사 PASS)
| exp | 내용 | 상태 |
|---|---|---|
| om | OMEGA 패킷 6 계열 × 8 루트 (978101–108), 입력 경계 진단 + RKL-1 | 완료 48/48 |
| ab | lw (978201–208) / sw (978211–218), ne 16/32, arm rkl0 rkl1 fixed rand nosel mix direct | 9 h 줄에서 정지 101/192 (루트 4–5 완전) |
| abv | id 재사용 버그 검증 (AB 스냅샷 + 토큰 수정만) | 2/2 동일 재현 |
| abx | AB 확장 루트 978205–206 / 978215–216 (같은 검증 코드) | 완료 44/44 (AB 셀당 6 루트) |
| e | 다생애: same (lw×3, 6 체인 × fresh/carry/carry_uni/rand), changed (sw→lw→sw, 5 체인 × fresh/carry) | 완료 34/34 |
| F | 탐구 | 미실행 (예산을 AB/E 로 이동, D11-09) |

## 분석
`python scripts_r011/analyze_r011.py ../analysis_r011` → `analysis_r011/R011_ANALYSIS.json` (AB 는 ab+abx 병합).

## 상태: R011 종료 (DEV)
- 문서 00–05, `R011_HYPOTHESES_AND_VERDICTS.json` (`scripts_r011/build_verdicts_r011.py`), 패키지 `R011_FINAL_20261201` (Drive).
- CPU 14.66 / 24 h. 남은 예산은 사용하지 않음.
- R012 (RKL-2: 내용 판별 세계, 연산자 양자화, 공통 상태공간 문법, 판별 탐구) 는 05 문서에 제안만 — 별도 승인 전 시작 금지.
- gradient 경로 (R12-F) 는 별도 사용자 승인 필요.
