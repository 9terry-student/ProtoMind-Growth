# P18 H014 출처, 선험 및 정보 누출 감사 (`PRIOR_AND_LEAKAGE_AUDIT`)

## 1. 지식·구조 출처 4분류 (P18 헌장 준수)

| 분류 | H014 구성 요소 | 과학적 주장 범위 |
| :--- | :--- | :--- |
| **`HUMAN_SPECIFIED_PRIOR`** | 입력/행동 계약 `(x in R^2, a in {0,1,2}) -> (y in R^2, x_next in R^2)`, 소형 `Warm` 인코더(`5->20->12`), 범용 연산자 원시 집합(`id, sq, abs, tanh, relu_pos, relu_neg, prod, local_gate`), Huber-Ridge 온라인 적합기, Sherman-Morrison 가상 학습 EVOI 수식, 비용 계수 `0.004`, kNN+잔차 기반 `ScopeModel` 알고리즘, 폐루프 계획기. | 설계된 계산 기반 및 귀납적 편향. **Core가 발명한 과학 이론이나 새로운 기본 연산자가 아님.** |
| **`EXTERNAL_RESEARCH_AGENT`** | 8종 합성 개발 세계(`W14-A..H`), Phase 1–5 실험 프로토콜, 용량 일치 비교군 8종, 2×2 요인·증거 교차·중단·적용범위 절제 설계, 게이트 기준. | 개발 검증 인프라. 동일 실행자가 생성기와 학습기를 함께 작성한 **개발 환경 한계**를 명시함(독립 블라인드 평가자 미확보). |
| **`PROTOMIND_CORE_GENERATED`** | A/B/C 관측에서 학습된 표현 가중치, D 잔차·반례에서 동적으로 선택·조합된 구체적 가설 표현식(`expr_spec`)과 경험적 분기 임계값 $\tau$, 각 가설의 학습된 적용 범위 상태(`SUPPORTED/REFUTED/OUT_OF_SCOPE/...`), 경험적 지지도, EVOI가 계산한 예상 가치 및 실제 선택된 질문·`STOP`/`ABSTAIN` 결정. | 공시된 계산 공간 안에서의 **경험 기반 구조 구성·가설 검증·탐구 의사결정**. 새로운 기본 연산자 발명이나 인간 미지 과학 원리 발견으로 과장하지 않음. |
| **`EVALUATOR_ONLY`** | 숨은 회전행렬, 부호, 세계군 이름(`family`), 참 평균 함수, 실제 잡음 분산, `W14_G` 숨은 비식별 메커니즘, 홀드아웃 참값, 실현 질문 가치 오라클(`REALIZED_ORACLE_VALUE`), 온라인 오라클. | 별도 OS subprocess(`evaluator.py`) 내부에만 존재. Core의 학습·가설 생성·EVOI·중단·범위 추정 경로에 일절 전달되지 않음. |

## 2. 정보 누출 차단 계약 (자동 테스트로 검증)

1. **OS 프로세스 격리 + SHA-256 사전 잠금**: 모든 `query`, `score`, `act` 요청은 평가기 응답 수신 전 `EXCHANGE.jsonl`에 SHA-256 해시와 함께 `fsync` 기록한다.
2. **AST 정적 누출 검사**: `core.py` 및 `rivals.py`에 세계군 이름(`W14_A..H`), `family`, `truth`, `rot`, `z_hidden` 등 평가기 전용 식별자가 단 한 건도 없음을 `test_h014.py`에서 AST로 자동 검증한다.
3. **EVOI 참조 풀 경계**: `V(q)` 계산은 Core가 접근 가능한 `warm.rows` 및 공개 `menu` 입력 상태에서만 수행하며 평가기 홀드아웃 입력이나 참값에 절대 접근하지 않는다.
4. **적용 범위(`ScopeModel`) 경계**: Stage A 스냅샷의 적용 범위는 오직 Stage A 관측 입력 $(x, a)$의 경험적 분포와 이후 관측된 잔차에서만 추정하며, `evaluator.py`의 실제 분할 경계(`x[0] > 0.44` 등)를 사전에 주입하지 않는다.
5. **완전 상태 봉인 및 결정론적 복원**: 모든 Core 체크포인트(`WARM.json`, `checkpoints/*.json`)는 가중치, 동적 가설 AST, 릿지 역행렬, 적용 범위 통계, 경험적 지지도, 로컬 PCG64 RNG 상태를 포함해 SHA-256 봉인하며 변조 시 즉시 거부한다.
