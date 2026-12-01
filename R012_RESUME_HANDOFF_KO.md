# R012 재개 인계 (NOUS-JEPA-FOUNDATION-012, 독립 DEV)

## 위치
- 로컬: `C:\Users\Home1\NOUS_R012\repo` (R011 저장소의 로컬 클론), 브랜치 `research/nous-jepa-f012-generative-learning` (기준 b20e4d6).
- Drive: `G:\내 드라이브\Claude outputs\FOUNDATION_012_GENERATIVE_LEARNING\` (최종 패키지 `R012_FINAL_20261201`).
- 체크포인트: `R012_EXECUTION_STATE.json` (`python code/scripts_r012/state_r012.py "메모"`), 설계 변경 `registry_r012/R012_DESIGN_LOG*.json` (D12-01 … D12-08).

## 코드
- Core `code/rkl2/` — `kse.py` (KSE 추정기·시간 순서 순차 부호), `core2.py` (평가기·라이브러리·학습기·양자화·개정·학습된 규칙), `inquiry.py` (EIG 탐구), `realize.py` (최소 실현, D12-05), `refactor.py` (라이브러리 인수분해, D12-07). Core 는 세계·실험 코드를 import 하지 않는다 (P0).
- 실험 `code/scripts_r012/` — `worlds12.py` (EVALUATOR_ONLY), `exp_k.py` / `exp_k2.py` / `exp_q.py` / `exp_q2.py` / `exp_l.py` / `exp_ldiag.py` / `exp_lrf.py` / `exp_f.py`, `analyze_r012.py k2`, `analyze_lrf_r012.py`, `build_verdicts_r012.py`, `p0_rkl2.py`, `check_r011_token.py`, `rerun_r011_suspect.py`, `package_r012.py`.

## 실행 규칙 (반드시)
- `code/` 에서 `python scripts_r012/runner12.py EXP --workers N --cap S --exp-budget-h H` (Git Bash, `PYTHONUTF8=1`). Job Object 로 실행기를 죽이면 자식도 종료 (시험 확인). 원장 `runs_r012/CPU_LEDGER.jsonl`.
- **실험 줄 = 예상 실제 CPU + workers × cap** 으로 정할 것 (열린 예약을 cap 으로 셈; D12-06). 관측 job CPU ≈ 50–150 s → cap 600 s 권장.
- 실행은 스냅샷에서 돈다. 여러 실험을 한 코어 버전으로 묶으려면 마지막 실험이 시작될 때까지 `rkl2/` 를 수정하지 말 것.
- 탐침은 `scripts_r012/meter12.py LABEL --cap S -- cmd`.
- gradient 경로: 등록만 (`GRADIENT_PATH_REGISTRATION_R012.json`), 별도 사용자 승인 없이는 실행 금지.

## 실험 (seed 981001–983999)
| exp | 내용 | 상태 |
|---|---|---|
| k | K v1 (D12-03 이전 코어): 12 우주 × 8 그룹 | 96/96 |
| k2 | K 를 공통 코어로 재실행 (주 결과) | 96/96 (56 + 40, D12-06) |
| q / q2 | 양자화 / + 최소 실현 | 12/12, 12/12 |
| l | 다생애 10 체인 × 7 arm | 70/70 (rand 5 실패 보존 + 재실행) |
| ldiag | carry 체인 라이브러리 감사 (EVALUATOR_ONLY) | 10/10 |
| lrf | 라이브러리 인수분해 (사후 확장) | 20/20 |
| f | 능동 탐구 8 우주 × 7 arm | 56/56 |

## 상태: R012 종료 (DEV)
- 문서 00–05, `R012_HYPOTHESES_AND_VERDICTS.json`, 분석 `analysis_r012/`, 패키지 `R012_FINAL_20261201` (Drive).
- CPU 8.49 / 24 h. 남은 예산은 사용하지 않음.
- R013 (지식 인수분해·신뢰 보정·이론 수준 스키마·선형 족 밖 원시·완전 전향 구조 학습·탐구, gradient 는 승인 시) 은 05 문서에 제안만 — 별도 승인 전 시작 금지.
