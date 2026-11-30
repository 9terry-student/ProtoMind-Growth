# NOUS-JEPA FOUNDATION-005 — 요약: KC-LOOM 통합과 자율 탐구

연구 ID NOUS-JEPA-FOUNDATION-005 · 2026-11-30 KST · 연구 책임 Claude Code Opus (`EXTERNAL_RESEARCH_AGENT`) · 판정 수준 **DEV** (확증 없음)
브랜치 `research/nous-jepa-f005-kc-loom-integration` (R004 `4cc114a` 계승, 공식 브랜치 미병합) · Drive `Claude outputs/FOUNDATION_005_KC_LOOM_INTEGRATION/`

## 한 문단 요약

R004의 LOOM 체계와 학습 체계를 하나의 좌표($\Psi=[1,x,L,z,h]$), 하나의 행동별 충분통계(OperatorStats, ASTRA 온라인 RLS·NIG 대수), 하나의 지식 원장(ASTRA NSKE 3상태 × OMEGA 생명주기, 전향 짝 신용) 위에 다시 세운 KC-LOOM을 구현하고, 관측 → 예측 → 결손 → 질문 → 행동 → 새 경험 → 지식 수정의 실제 순환을 만들었다. 16 논리 코어 CPU에서 **1,360개 job**(E1 560, P1 40, E1v2 360, E3 160, E4 120, E5 50, E6 72, G-C 48)을 실행했고 최종 실패 0 (E6 5 job은 결함 수정 후 같은 시드로 재실행, 원본 보존). 가장 강한 결과는 (1) 전향 신용으로 입장시킨 문법 지식 위의 학습(지식 조건 학습)이 학습만 하는 같은 모델보다 확실히 낫다는 것(poly 0.07–0.60, 8/8), (2) 행동별 닫힌형 판독 + GRU 재귀 + 문법 지식(KC v2)이 GRU 세계 모델보다 poly·mode에서, 그리고 **편향 경험에서 미경험 행동 순서 합성**(pend 0.39–0.55, noncomm 0.01)에서 낫다는 것, (3) Core가 결손으로 새 문맥을 여는 학습 일정이 알리지 않은 세계 변화 후 오차를 6–100배 줄이며 그 이득이 갱신 빈도가 아니라 문맥 구분에서 온다는 것, (4) lag 비 검정이 근사 법칙을 정확 법칙과 구분한다는 것이다. 반대로 R005 초기 후보인 **행동별 전이 행렬 tanh 재귀는 GRU보다 1.2–10배 나빠 반증**됐고, 적용 범위 게이트는 진자 외삽을 해결하지 못했으며, 능동 탐구의 이득은 선택된 경험 자체(Yoked-GRU도 같은 이득)이고, 가중치·지식 재사용은 부정적 전이를 막았지만 이득을 내지 못했다. 강한 재귀 기준선과 R004의 더 나은 체계 대비 **일반적 우위는 확립되지 않았다**.

## 주요 판정

| 질문 | 결과 |
|---|---|
| 지식 조건 학습 | **지지** (E1: poly 0.07–0.60, hidden 0.33–0.46, 8/8) |
| KC v2 vs GRU (새 root) | **지지**: poly 0.11–0.40, mode 0.67–0.80, 편향 경험 합성 pend 0.39–0.55, noncomm 0.01; pend 균등·hidden 미결 |
| KC vs R004 더 나은 체계 (R5-H1) | **미충족**: gate·mode 비열등, poly·noncomm 열세 (지식 전용 전문가로의 원장 전환이 검정력 부족으로 4/112) |
| 행동분해 tanh 재귀 | **개발 반증** (GRU 대비 1.2–10배 열세) |
| 적용 범위 게이트 (R5-H3) | **미지지** (pend shift 0.86–0.92 미결, hidden 손해) |
| 능동 탐구 (R5-H6) | 경험 선택 효과 실재 (pend 지식 코어 0.51, gate 희귀 국면 경험 2배), **KC 고유 이득 없음** (Yoked-GRU 0.48); mode에서는 해로움 |
| 법칙: 정확/근사 구분 | **지지** (근사 2차 법칙 88–100% 근사로 분류, 거짓 정확 승인 0) |
| 법칙: 비다항 불변량 구성 | 부분 (|상관| 1.00, 정답 0.5, 사전 확장 시 거짓 공통 법칙 0.38–0.50) |
| 능동 법칙 시험 | 미지지 (0.62 vs 수동 0.88) |
| 재사용 (R5-H5) | 부정적 전이 차단 (원장이 warm 0/30 채택), 지식 형성 지연 단축 (10.8→8.5 에피소드), 오차 이득 없음 |
| 적응 일정 (E6) | **지지** 변화 후 0.01–0.17 (3세계 6/6); 문맥 재시작 없는 같은 결정은 열세; 거짓 재시작 비용 |
| G-C (OMEGA v4.2, 새 root) | OperatorStats = OMEGA ridge (0.0); 원장 48/48 올바른 유지; RPI 필터 지식 조건화로 KC-AF 오차 0.07–0.17배, OMEGA GRU 대비 지지, OMEGA Compact 대비 열세 |

## 문서

| 문서 | 내용 |
|---|---|
| `NOUS_JEPA_R005_01_MODEL_AND_MATH_KO.md` | KC-LOOM 모델과 통합 계산 원리 |
| `NOUS_JEPA_R005_02_EXPERIMENT_RESULTS_KO.md` | E1, P1, E1v2, E3, E4, E5, E6, G-C 결과와 판정 |
| `NOUS_JEPA_R005_03_ASTRA_OMEGA_INHERITANCE_KO.md` | 실제 ASTRA·OMEGA 계승 내역, 최신 상태 확인 |
| `NOUS_JEPA_R005_04_FAILURE_LOG_KO.md` | 실패·수정·중단, 중단 규칙 발동 기록 |
| `NOUS_JEPA_R005_05_ARCHITECTURE_VERDICT_AND_R006_KO.md` | 아키텍처 판정, R006 우선 아키텍처 (KC-LOOM-P) |
| `R005_HYPOTHESES_AND_VERDICTS.json` | 가설별 판정 |
| `R005_RESUME_HANDOFF_KO.md`, `R005_EXECUTION_STATE.json` | 이어받기 |
| `registry_r005/` | 시드·gradient 경로·실행 계약·권한 스냅샷·P1 결정 (실행 전 작성) |
| `analysis_r005/R005_ANALYSIS.json` | 전체 분석 (재생성: `code/scripts_r005/analyze_r005.py`) |
| `runs_r005/` (Drive: `R005_runs.zip`) | 원시 결과 1,360 job (+ 실패 원본) |

## 권한 준수

공식 등록부·동결 코드·보호 시드·공식 판정 변경 0. 새 gradient 경로는 실행 전 R005 전용으로 등록. DEV 시드 951001–953999 (기존 모든 범위와 충돌 0). OMEGA 코드는 새 root에서 읽기 전용으로 실행. 평가자 정보는 학습·선택·게이트·원장 결정에 쓰지 않았다 (정적 검사 통과).
