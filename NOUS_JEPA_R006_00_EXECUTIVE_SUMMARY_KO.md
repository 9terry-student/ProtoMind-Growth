# NOUS-JEPA FOUNDATION-006 — 요약: 전향 지식 형성과 지식 기반 재귀 탐구

연구 ID NOUS-JEPA-FOUNDATION-006 · 2026-11-30 KST · 연구 책임 Claude Code Opus (`EXTERNAL_RESEARCH_AGENT`) · 판정 수준 **DEV** (확증 없음)
브랜치 `research/nous-jepa-f006-recursive-discovery` (R005 `e039eb5` 계승, 공식 브랜치 미병합) · Drive `Claude outputs/FOUNDATION_006_RECURSIVE_DISCOVERY/`

## 한 문단 요약

R005 KC-LOOM 위에 새 패키지 `hcd`를 구현했다: 모든 예측기를 하나의 단계 함수 인터페이스로 묶고, Core가 **모든 에피소드를 관측하기 전에 예측해 생애 전체의 전향 신용을 누적**하는 KC-LOOM-P(과거 사후 혼합), 옛 문맥을 버리지 않고 **보존·재활성화**하는 문맥 라이브러리, Core가 자기 자료로 형성하는 **잠재 모드 가설**, 경쟁 가설의 예측 차이를 nats로 재서 행동열을 고르고 실현 정보로 탐구 가치를 스스로 보정하는 **가설 조건 탐구(HCD)**, 이전 생애 지식을 좌표 함수·연산자 함수·행동 대응으로 분해하는 **기능적 재사용**, 입장한 지식을 다시 문법의 인자로 쓰는 **재귀 합성**이다. 16 논리 코어 CPU에서 등록 실험 <<NJOBS>> job을 실행했다. 가장 강한 결과는 (1) KC-LOOM-P가 R005의 일회성 원장 선택보다 hidden·poly·noncomm에서 0.1–0.7배 오차를 내고 R003 LOOM_full과 poly·noncomm에서 같아져 R005의 열세를 해소했으며, GRU 세계 모델보다 hidden·poly·mode·gate·noncomm에서 낫다는 것, (2) A→B→A에서 옛 문맥을 보존·재활성화하면 복귀 직후 오차가 재시작보다 0.17–0.71배(4세계 8/8)이고 정답 문맥을 아는 참조선과 같아진다는 것, (3) 이전 생애의 좌표 함수를 새 원장에 다시 제안하면 지식 형성이 평균 1.3–2.1 에피소드 빨라지고 초기 오차가 0.10–0.27배가 된다는 것, (4) Core가 "x²의 기억", "x²·y" 같은 깊이-2 합성 좌표를 스스로 만들어 인증한 사례(16 생애 중 6)가 있고 그때 오차가 5–14배 줄었다는 것, (5) 한 생애 안에서 형성한 지식을 다음 형성에 쓰지 못하게 하면(Parent-OFF) hidden에서 생애 끝 오차가 3.3배가 된다는 것이다. 반대로 **HCD 탐구는 예측에서 Info·R005 탐구·균등 행동보다 낫지 않았고**, 진자 외삽에서는 강한 기준선(ESN) 대비 2.7배 열세가 남았으며, 연산자 함수 사전은 강도를 1단계 오차로 고른 탓에 일부 가족에서 해로웠고, 연속 표류에서는 보존된 문맥이 거짓으로 재활성화됐다.

## 주요 판정

| 질문 | 결과 |
|---|---|
| 생애 전향 전문가 학습 vs R005 sel (H6-1) | **지지**: hidden 0.62 (u) / 0.11 (shift), poly 0.67 / 0.36, E1b noncomm 0.52–0.59; gate·mode·E1b pend 비열등; pend 균등 미결 |
| vs GRU (같은 기울기 예산, H6-2a) | **지지**: hidden 0.70/0.16, poly 0.18/0.03, mode 0.63, noncomm 0.003; gate 0.85 소폭; pend 미결 |
| vs 강한 기준선의 나은 쪽 (H6-2b) | 혼합: hidden·poly·noncomm 지지 또는 동률, mode·gate 동률, **pend 2.7배 열세 (ESN)** |
| 최선 전문가 대비 후회 (H6-3) | 대부분 0.1% 이내; mode 3%, 편향 경험 pend 13% |
| 문맥 보존·재활성화 vs 재시작 (H6-5) | **지지**: 복귀 직후 0.17–0.71 (4세계 8/8) |
| 새 문맥·표류 (H6-6, H6-7) | 새 문맥 비열등(3/4); 표류 hidden 1.21배 열세 |
| HCD vs Info / R005 / 균등 (H6-8) | <<E2_LINE>> |
| 경험·구조·상호작용 분해 (H6-10) | <<E2_YOKED>> |
| 좌표 함수 재사용 (E4) | **지지**: 5 에피소드 오차 0.10 (permpoly), 0.27 (polyfam), 탐침 손해 없음 |
| 연산자 함수 사전·행동 대응 (H6-11) | 대응 추론 48/48 정확; 사전은 혼합 (pendfam 0.68 / permcomm 1.3–1.6 / permpoly@20 2.2) |
| 재귀 합성 (H6-13) | 깊이-2 좌표 6/16 생애 입장·인증, 입장 시 5–14배; 평균 효과 미입증; 대조 세계 비용 없음 |
| 가설 기반 법칙 시험 (H6-14) | 혼합: 공통 법칙 0.75 (최고), 조건부 법칙 0.375 (R005 0.625) |
| 지식 → 다음 지식 (H6-15) | **부분 지지**: Parent-OFF 대비 hidden 0.30 (6/6), modek 0.62 (비열등) |
| 잘못된 지식 (H6-16) | 초기 손해 hidden 5배; 생애 끝 유의한 잔여 손해 없음 (회복 방향) |
| 통합 순환 안의 탐구 vs 수동 (H6-17) | 미지지 (0.55–0.87, 미결) |

## 문서

| 문서 | 내용 |
|---|---|
| `NOUS_JEPA_R006_01_MODEL_AND_MATH_KO.md` | 구현 모델과 수학 원리, R005와의 차이 |
| `NOUS_JEPA_R006_02_EXPERIMENT_RESULTS_KO.md` | E1–E6 결과와 판정 |
| `NOUS_JEPA_R006_03_HYPOTHESES_AND_KNOWLEDGE_FORMATION_KO.md` | 자율 가설·지식 형성 사례, 재귀적 지식 발전 |
| `NOUS_JEPA_R006_04_ASTRA_OMEGA_INHERITANCE_KO.md` | ASTRA·OMEGA 계승과 통합 기여, 남은 병목 |
| `NOUS_JEPA_R006_05_FAILURE_LOG_KO.md` | 실패·수정·중단, R005 job 수 대조 |
| `NOUS_JEPA_R006_06_ARCHITECTURE_VERDICT_AND_R007_KO.md` | 원리별 판정, R007 제안 |
| `R006_HYPOTHESES_AND_VERDICTS.json` | 가설별 비교와 요약 판정 (분석에서 기계적으로 생성) |
| `R006_RESUME_HANDOFF_KO.md`, `R006_EXECUTION_STATE.json` | 이어받기 |
| `registry/` | 시드·gradient 경로·실행 계약·권한 스냅샷·설계 기록 (실행 전 작성, 시각은 커밋 기준) |
| `analysis/` | 전체 분석 JSON, 결과 표(자동 생성), 평가자 전용 진단 |
| `R006_runs.zip` | 원시 결과 전체 (모델 상태는 각 결과 JSON 안), 실패 원본, 대기열 로그 |

## 권한 준수

공식 등록부·브랜치·보호 시드·공식 판정 변경 0. 새 DEV 시드 954001–956999 (충돌 검사: 원시 정수 일치 5건은 실수 소수부·해시·시각, `SEED_COLLISION_ADJUDICATION_R006.json`). gradient 경로는 실행 전 R006 전용으로 등록. 평가자 정보는 학습·선택·원장·탐구 가치·문맥 결정에 쓰지 않았다 (정적 검사 통과). ASTRA·OMEGA 공식 코드는 읽기만 했다.
