# NOUS-JEPA R008-00 — 요약: 생성적 지식 신용과 자율 지식 구성

| 항목 | 내용 |
|---|---|
| 연구 ID | NOUS-JEPA-FOUNDATION-008 (KC-LOOM-G, GKC) |
| 날짜 | 2026-11-30 |
| 수준 | 독립 DEV. 확증 실험과 공식 브랜치 병합은 하지 않았다 |
| 출처 분류 | 설계·세계 `EXTERNAL_RESEARCH_AGENT` / 문법·규칙·문턱 `HUMAN_SPECIFIED_PRIOR` / 지식·계보·GKC `CORE_GENERATED` / 참 구조·NMSE·반사실 위험 `EVALUATOR_ONLY` |
| 브랜치 | `research/nous-jepa-f008-generative-knowledge` (기반 R007 `e941718`) |
| Drive | `G:\내 드라이브\Claude outputs\FOUNDATION_008_GENERATIVE_KNOWLEDGE\` |
| 계산 | 등록 job 735개, 44.7 CPU-h (목표 ≤ 60). 경사 경로 155 CPU-s |

## 한 문단 요약

- R008은 지식의 가치를 두 가지로 나눴다.
  - 지금의 예측 기여 (C_pred).
  - 미래 지식을 만드는 생성 기여 (C_gen).
- Core가 계보만으로 생성 신용 (GKC)을 추정하게 했다.
- 생성기를 기능적 COMPOSE/MODIFY로 다시 설계했다.
- 결과는 다음과 같다.
  - **KC-LOOM-G는 R007 통합 주기를 넘지 못했고**, GKC는 **시험될 조건을 얻지 못했다**. 8채널 합성 세계에서 64 에피소드 안에 참 생성 구조가 거의 형성되지 않았다.
  - 대신 인과 분리 실험 (Yoked)이 **경험 선택이 지식 형성의 지배 변수**임을 보였다.
    - Core가 고른 행동 계획은 같은 생성기의 수동 경험보다 오차를 4–5배 낮춘다.
    - 그 가치는 잡음이 아니라 행동 순서에 있다.
  - 공식 ASTRA K2는 독립 EM 모드 모형보다 3–4배 낫다.
  - 일반 시간 범함수 연산은 OMEGA Compact를 지연 가족에서 넘는다 (표현 이득).
  - Core는 자기 손실로 문맥 구조를 맞게 고른다.

## 핵심 결과 (상세: 02 문서)

| 결과 | 수치 |
|---|---|
| KFV 경험 vs 수동 (같은 생성기) | 0.22 / 0.18 SUPPORT (E1) |
| 행동 재연 vs 원본 / vs 수동 | 1.01 UNRES / 0.23 SUPPORT (E1) |
| 수동 데이터에서 지식 생성기 vs leaf | 2.00 INFERIOR (E1) |
| GKC 생성기 vs 열거 / vs beam (comp8h) | 0.80 UNRES / beam 1.10 INFERIOR (E2) |
| 부모 내용 대조 4종 | 0.94–1.00, 검정력 없음 (E2) |
| GKC vs C_pred의 생성 기여 순위 | ρ 0.18 vs −0.02, 결정 불가 (E3) |
| 공식 K2 vs EM2 | 0.24 SUPPORT; 메타학습 추가 0.67 (E4b) |
| 시간 나무 vs OMEGA Compact | delay 0.066, variable 0.12 SUPPORT; integrator 1.57 INFERIOR (E5) |
| 문맥 select vs 최선 고정 | mixed 0.89 SUPERIOR_SMALL; poly drift 1.28 INFERIOR (E7) |
| KC-LOOM-G vs R007 주기 / vs 수동 | 0.98 UNRES / 0.78 SUPPORT (E8) |

## 정정 (R007 문서)

R007 최종 문서의 "K2/EBOF 실행 코드가 없다"는 틀렸다.

- ASTRA R41 QR 동결 소스에 있다. sha256 `248f1bff…e0da`, 28/28 일치.
- R008은 K2를 실행했다.
- 단, EBOF kind는 이 설계 (단일 창)에서 선택되지 않았다 (0/576).
- NSKE는 통합하지 않았다 (04 문서).

## 선행 번들 (복원 순서)

R008 브랜치 번들은 범위 번들 `e941718..HEAD`다. 다음 순서로 복원한다.

1. R004 번들 (`FOUNDATION_004_KOOPMAN_JEPA_LOOM`)
2. R005 `R005_branch_e039eb5.bundle` (`FOUNDATION_005_KC_LOOM_INTEGRATION`)
3. R006 `e039eb5..46afebd` (`FOUNDATION_006_RECURSIVE_DISCOVERY`)
4. R007 `46afebd..e941718` (`FOUNDATION_007_KNOWLEDGE_FORMATION/R007_FINAL_20261130T0958Z`)
5. R008 번들

GitHub 원격 브랜치는 전체 이력을 갖는다.

외부 읽기 전용 참조:

- ASTRA R41 QR zip
- OMEGA v4.2 (R005 패키지)

## 문서

| 번호 | 내용 |
|---|---|
| 00 | 이 요약 |
| 01 | 모형과 수학 (GKC, 생성기, 시간 나무, 탐구, K2) |
| 02 | 실험 결과 E1–E8 |
| 03 | GKC와 계보 기록 (`analysis_r008/R008_LINEAGE_RECORDS.json`) |
| 04 | ASTRA·OMEGA 상속 (K2/EBOF 정정, NSKE, 시간 표현) |
| 05 | 실패·설계 변경 (D8-01 – D8-07) |
| 06 | 구조 판정과 R009 제안 |

부속 파일:

- `R008_HYPOTHESES_AND_VERDICTS.json` (H8-1 – H8-20)
- `R008_EXECUTION_STATE.json`
- `R008_RESUME_HANDOFF_KO.md`
- `registry_r008/` (권한 스냅숏, seed 할당·충돌 판정, 경사 경로 등록, 실행 계약, 설계 기록)

## R009 (제안, 시작하지 않음)

- 생성이 실제로 일어나는 조건 (E1 KFV 데이터)에서 GKC를 개입으로 시험한다.
- 계보에 compose/modify를 구분한다.
- Core 쪽 데이터 조건부 생성기 선택.
- 개입 기반 형성 지표.
- ASTRA EBOF (다중 창)·NSKE 실제 시험.
- 행동 조건 적분 연산.
- 식별–예측 교환 탐구.
- 예산 ≤ 40 CPU-h. 06 문서 참조.
