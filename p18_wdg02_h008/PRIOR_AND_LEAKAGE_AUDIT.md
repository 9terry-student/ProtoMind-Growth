# P18 H008 선험 조건 및 정보 경계 감사 (PRIOR_AND_LEAKAGE_AUDIT)

- **연구 ID:** `H-P18-H008-FUNCTIONAL-CONCEPT-AND-REVISION`
- **목적:** 외부 설계 선험(`HUMAN_SPECIFIED_PRIOR`), 연구 에이전트 프로토콜(`EXTERNAL_RESEARCH_AGENT`), Core 자율 형성 구조(`PROTOMIND_CORE_GENERATED`), 평가자 비공개 진실(`EVALUATOR_ONLY`)을 엄격히 분리하고, H007에서 발견된 `family` 계획기 누출 및 질문 초기 상태 혼입이 H008에서 원천 차단되었음을 명시한다.

---

## 1. 4종 출처 태그 분리

1. **`HUMAN_SPECIFIED_PRIOR` (외부 설계 일반 연산자·규칙):**
   - 2차 다항 게이트 변수투영 탐색기(`RegimeGateNode`), 다중 출력 ALS 공유 요인 분해기(`SharedFactorNode` 및 Phase 4 복수 공유 요인 분해), 좌표 불변 PCA minor-PC 부호 일관성 검정 및 마할라노비스 레버리지
   - 공정 공통 변화 감지·원인 구별기(사전 기준선 대비 비율 `revision_baseline_ratio=2.4` + 5스텝 40백분위 `q40 > 0.18` + 채널 공변동 비교)
   - 5종 적용 범위 상태 전이 규칙(`VALID_IN_SOURCE`, `PREDICTIVE_IN_TARGET`, `TARGET_UNIDENTIFIABLE`, `TARGET_REFUTED`, `HOLD_PENDING_EVIDENCE`)
   - 구조화된 실패 기억 스키마(`FailureMemory`: 제안 구조, 예측/범위, 반증 관측/레버리지 조건, 재검증 트리거; 영구 블랙리스트 금지)
   - 공개 수치 가중치 기반 3스텝 모델 트리 탐색기(`LOOKAHEAD_3`)
2. **`EXTERNAL_RESEARCH_AGENT` (실험 프로토콜·세계군):**
   - `H8_E_SHARED`, `H8_E_PRIVATE`, `H8_F_OUTLIER`, `H8_A_STATIC_COND`, `H8_B_LATENT` + `D1..D5`, `H8_FM_TRAP`, `H8_FM_REVALID`, `H8_D_SCOPE`, `H8_G_COMP`, 2×2 요인 대조, 개념 인과 분기, 실패 기억 5-arm 대조, B-종료 봉인 분기 6-arm 질문 절제
3. **`PROTOMIND_CORE_GENERATED` (Core가 오직 경험만으로 생성·판정):**
   - 각 세계의 게이트 방향 벡터 $\beta$, 비밀 공유 출력 집합(단일 또는 복수), 각 노드·채널의 적용 범위 판정, 실패 기억 기록 및 재승인 결정, 원인 구별에 따른 공유 노드 vs 사적 분기 선택 개정, 능동 질의 및 2스텝 합성 프로브
4. **`EVALUATOR_ONLY` (별도 프로세스 평가자 내부 비공개 진실):**
   - 숨겨진 물리 법칙, 회전·순열 행렬 $Q$, 행동 순열 $\alpha$, 비밀 공유 집합, 조건 경계, 무작위 변화 시점 `shift_step`, 마스킹 변수, 사후 봉인 후 `ORACLE_STRUCTURE` 베이즈 하한

---

## 2. 정보 경계(Information Boundary) 강화 사항

1. **별도 프로세스 격리:** `evaluator.py`는 독립 서브프로세스로 실행되며, `core.py`, `rivals.py`, `study.py`는 `world.py`와 `evaluator.py`를 절대 임포트하지 않는다.
2. **`family` 문자열 전달 원천 제거:** H007과 달리 `goal_start`는 공개 수치 보상 가중치 벡터 `reward_weights = [w0, w1, w2, w3]`와 `target`, `horizon`만 반환한다. `core.py` 및 `rivals.py`의 어떠한 메서드도 `family` 인자를 받지 않는다(`test_h008.py` AST 함수 파라미터 감사로 자동 강제).
3. **B-종료 체크포인트 동일 분기:** `seal_b_checkpoint()`가 가중치·노드·그래프·실패 기억·`rng.bit_generator.state`·카운터의 SHA-256을 기록하고, 모든 Target C/D 및 질문 비교군이 동일 봉인 체크포인트에서 분기함을 검증한다.
4. **사람이 해석한 교훈 주입 금지:** `FailureMemory`에는 오직 Core 자신의 반증 수치(오차, off-manifold 상관 부호 반전, 레버리지 벡터, 후보 출력 집합)만 기록되며, 외부 연구자가 작성한 텍스트 교훈이나 정답 힌트를 일절 주입하지 않는다.
