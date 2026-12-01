# R013 재개 인계 (NOUS-JEPA-FOUNDATION-013, 독립 DEV)

## 위치
- 로컬: `C:\Users\Home1\NOUS_R013\repo` (R012 저장소의 로컬 클론), 브랜치 `research/nous-jepa-f013-meta-knowledge` (기준 2b0ab30).
- Drive: `G:\내 드라이브\Claude outputs\FOUNDATION_013_META_KNOWLEDGE\`.
- 체크포인트: `R013_EXECUTION_STATE.json` (`python code/scripts_r013/state_r013.py "메모"`), 설계 변경 `registry_r013/R013_DESIGN_LOG*.json` (D13-01 … D13-08).

## 코드
- Core `code/rkl3/` — `kse3.py` (KSE + 포함 사전), `algebra.py` (인수 단어·Bayes factor 공유 검정·개념/개정), `schema.py` (생성 스키마), `core3.py` (RKL-3: 단어·귀추 후보, 개념 등록, 생애 말 통합), `nonlin.py` (RKL-3X: 사건 게이트·곱 구성). rkl2 는 동결된 채 import.
- 실험 `code/scripts_r013/` — `worlds13.py` (EVALUATOR_ONLY), `chain13.py` (팔·대조·주입), `exp_m/l2/n/r/t/ff/x.py`, `analyze_r013.py`, `p0_rkl3.py`, `make_registry_r013.py`.

## 실행 규칙
- 실험은 동결 스냅샷에서 실행: v1 (`runs_r013/_frozen_v1`: M, T, R, L2, N), v2 (`_frozen_v2`: FF, X; RKL3 동작은 v1 과 동일 확인).
- 큐: `queue13.sh` → `runs_r013/QUEUE_v1.log` (QUEUE_DONE), `queue13_v2.sh` → `QUEUE_v2.log` (v1 종료 대기 후 실행).
- 원장 `runs_r013/CPU_LEDGER.jsonl`; 실험 줄 = 예상 + workers × cap.
- gradient: 등록만 (`GRADIENT_PATH_REGISTRATION_R013.json`), 별도 승인 전 실행 금지. R014 는 제안만.

## 실험 (seed 984001–986999, 985152·986030 제외)
| exp | 내용 | 루트 |
|---|---|---|
| m | 숨은 원자 자연 체인 (주) 7 팔 × 12 | 984101–112 |
| t | 작은 n 신뢰 (부모→자식) 10 팔 × 12 | 984501–512 |
| r | 개정·반증 전파·주입 6 팔 × 10 | 984401–410 |
| l2 | R012-L 설계 재검증 4 팔 × 12 | 984201–212 |
| n | 공통 구조 없음 (음성 대조) 3 팔 × 8 | 984301–308 |
| ff | 완전 전향 (에피소드 단위) 3 팔 × 12 | 984611–622 |
| x | 비선형 구성 (사건·곱) 4 팔 × 8 | 984631–638 |

## 상태: R013 종료 (DEV)
- 실험 (모두 완료; T 는 실험 줄로 102/120): m 84, t 102, r 60, l2 48, n 24, ff 36, x 32, rs 20 (사후), ms 12 (사후). 동결 스냅샷 v1/v2/v3.
- 분석 `analysis_r013/R013_ANALYSIS.json`, 요약 `R013_SUMMARY.txt`; 판정 `R013_HYPOTHESES_AND_VERDICTS.json` (지지 2 · 부분 5 · 불지지 6 + 사후 탐색 기록).
- 문서 00–05 (KO). CPU 13.82 / 24 h — 남은 예산은 사용하지 않음.
- 재현: `cd code && python scripts_r013/analyze_r013.py && python scripts_r013/build_verdicts_r013.py`; 패키지 `python scripts_r013/package_r013.py OUT`.
- R014 (공동 설명·반사실 신용·예측하는 이론·개입에 의한 정체성·새 원시 족; gradient 는 승인 시) 는 05 문서에 제안만 — 별도 승인 전 시작 금지.
- 교훈: 실행 전 각 실험 줄에 대해 "예상 CPU + workers × cap ≤ 줄" 을 스크립트로 검사할 것 (F13-07).
