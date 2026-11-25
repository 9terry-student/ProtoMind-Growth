# P18 H015 설계 및 출처 감사 (`H015_DESIGN_KO`)

- **연구 ID**: `H-P18-H015-LATENT-STATE-AND-TEMPORAL-DISCOVERY`
- **과학적 상태**: `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD` · `NOT_INDEPENDENTLY_VERIFIED`

## 1. 핵심 방향 전환 (H014 반증 반영)
- **제외된 반복 반증 구조**: 고정 RFF 성장, 단계별 동결 슬롯, 학습 의존 COW, 4종 잔차 가설 휴리스틱, 닫힌 가설 공간 가상학습 EVOI, 무조건 과거 모델 전역 재사용.
- **계승하는 기반 도구**: 학습 가능한 표현, 강건 회귀/구조 탐색, 실행 가능 버전 스냅샷, SHA-256 예측 잠금, 순차 관측 반영, 결정론적 체크포인트 복원, 비용·불확실성 임계값 중단, 독립 적용 범위 검증.

## 2. 출처 4분류 및 정보 경계 (`PRIOR_AND_LEAKAGE_AUDIT`)
- **`HUMAN_SPECIFIED_PRIOR`**: 연속 관측·행동 인터페이스 `(o_t in R^2, a_t in {0,1,2}) -> (o_{t+1} in R^2, y_t in R)`, `DISCOVERY_CORE`의 게이트 순환 상태 업데이트 `z_t = (1-g_t) z_{t-1} + g_t tanh(W_z z_{t-1} + W_o o_t + W_a a_{t-1})`, 교차검증 Markov 충분성 검정 및 L1 기억 게이트 $\alpha_{\text{mem}}$, 강건 Huber 손실, 8개 순차 비교군 구조, 불확실성 임계값 중단 규칙.
- **`EXTERNAL_RESEARCH_AGENT`**: `T1`–`T7` 시간적 세계 생성기(`evaluator.py`), 9종 인과 개입 프로토콜(AI-Edison WDG-01c10의 비동치 내용 치환·함수 동치 불변성·sham 대조 방법론 참고), 보조 경계 탐침 비교군(Track B Inquiry-019의 독립 범위 검증 안전성 참고).
- **`PROTOMIND_CORE_GENERATED`**: 경험 궤적에서 판정한 기억 필요 여부(`memory_gate` 활성/억제), 학습된 잠재 상태 궤적 `z_t`, 전이/예측 가중치, 실제 선택한 연속 탐색 행동열 및 중단 결정. **(고정 차원 `d_z=8` 은닉 상태 학습은 구조 성장이 아닌 기능적 내부 상태 표현 형성으로만 분류한다.)**
- **`EVALUATOR_ONLY`**: 참 잠재 상태(`u_t`, 래치 `s_t`, 에너지 `e_t`), 지연 길이 `d`, 숨은 전이식, 세계군 이름(`T1..T7`), `T6` 숨은 메커니즘 `z_hidden`, `ORACLE_STATE_DIAGNOSTIC`의 참 상태 입력, 온라인 계획 오라클(별도 OS 서브프로세스 격리 + AST 정적 검사).

## 3. 단계별 실험 계약
- **Phase 1 (내부 상태 형성 및 9종 인과 개입)**: 30개 독립 평가 세계(`T1`–`T6`, 각 5세계)에서 8개 학습 비교군(`MARKOV_CURRENT_ONLY`, `FIXED_HISTORY_WINDOW`, `ADAPTIVE_HISTORY`, `LINEAR_STATE_SPACE`, `SMALL_GRU`, `TEMPORAL_MLP`, `PREDICTIVE_STATE_BASELINE`, `DISCOVERY_CORE`) + 평가자 전용 `ORACLE_STATE_DIAGNOSTIC`을 동일 18개 학습 에피소드(`18 × 16 = 288` 스텝), 동일 `d_z=8` 용량, 동일 `55` 에폭/예산으로 비교한다. 이어 동일 학습 완료 체크포인트에서 9종 기능적 인과 개입(원본, 평균-기저선 기억 차단, 동일길이 이력 교란, 시간순서 셔플, 무관 이력 sham 교란, 동일차원 무관 상태 치환, 기능적 비동치 내용 치환 + 직교 동치 불변성 검사, 원본 복구, 차단 후 동등 예산 재적응)을 수행한다.
- **Phase 2 (연속 행동열 기반 시간적 탐구)**: 30개 세계(`T1`–`T6`)에서 6개 초기 에피소드 이후 10개 연속 에피소드(무료 리셋 메뉴 없음; 실제 상태 전이 궤적) 동안 6개 탐구 정책(`RANDOM_SEQ`, `UNIFORM_COVERAGE_SEQ`, `UNCERTAINTY_SEQ`, `UNCERTAINTY_THRESHOLD_STOP_SEQ`, `FAILURE_RIVAL_TEMPORAL_SEQ`, `GENERAL_SEQ_ACTIVE`)을 비교하고 미경험 행동열 MSE, 행동 비용, 온라인 계획 regret, 과잉 탐구를 측정한다.
- **Phase 3 (세계 A→B 잠재 상태 재사용)**: 16개 독립 쌍(`T7`: `SHARED_FULL`, `SHARED_PARTIAL`, `SHIFTED_INTERFACE`, `UNRELATED_NO_SHARE` 각 4세계)에서 World A로 학습한 상태 표현을 World B(8 에피소드)에 적용할 때 7개 조건(`PRIOR_STATE_REUSE`, `PRIOR_STATE_BLOCK`, `PRIOR_CONTENT_SWAP`, `GENERAL_GRU_TRANSFER`, `FULL_EXPERIENCE_REPLAY`, `SCRATCH_TRAINING`, `EXACT_RESTORE`)을 비교하며, 최종 예측 재사용과 신규 동역학 학습 효율(학습 곡선 2/4/8 에피소드)을 분리 측정한다.
- **보조 연구 (적용 범위 및 능동 경계 탐침, Section 11)**: 별도 6개 시드(`995801..995806`)에서 `FIXED_EMPIRICAL_SCOPE`, `H014_ONLINE_SCOPE`, `UNIFORM_BOUNDARY_EXPLORE`, `ACTIVE_BOUNDARY_PROBE`, `GENERIC_OOD_RETRAIN`을 동일 경계 증거 교차와 함께 비교한다.
- **Phase 4 (선택적 확장, 엄격 관문)**: `H015_PROTOCOL.json["phase4_gate"]`의 두 조건(T2–T5에서 Markov 대비 `>=0.025` & GRU 비열등 + T1 과잉기억 우위; Phase 2에서 `FAILURE_RIVAL_TEMPORAL_SEQ`가 `RANDOM_SEQ`·`UNIFORM_COVERAGE_SEQ` 모두 대비 `>=0.012`)을 모두 통과할 때만 개시한다.
