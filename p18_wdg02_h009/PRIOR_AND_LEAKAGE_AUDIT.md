# P18 H009 선험 지식 및 정보 경계 감사 (`PRIOR_AND_LEAKAGE_AUDIT.md`)

- **연구 ID:** `H-P18-H009-COMPOSITIONAL-CONCEPT-DISCOVERY`
- **과학적 상태:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`

---

## 1. 4-분류 출처 태그 (Provenance Classification)

본 연구의 모든 구성 요소는 다음 4가지 출처 태그로 엄격히 분류한다.

| 태그 | 정의 | H009 내 구체적 항목 |
|---|---|---|
| `PROVIDED_GENERIC_OPERATOR` | 연구자가 제공한 도메인-비특이적 계산 원시 연산자 및 학습 규칙 | RFF 특징 사상 $\phi_{\text{RFF}}(x,a)$, 릿지 회귀, 잔차 기반 일반 임계 게이트 탐색기 $\sigma(\beta(w^\top x - \tau))$, 잔차 기반 일반 1차원 비선형 투영 탐색기 $g(u^\top [x,a])$, 일반 2차/이중선형 합성 특징 생성기 $\Psi_{\text{comp}}([x, a, \mathbf{z}])$ (외부 OOS 검증 + 복잡도 페널티로 스크리닝), 개념 의존성 DAG 추적기, 변화 탐지·선택적 전파 규칙, 반증 가설 직렬화 및 재실행 불일치 계산기 |
| `CORE_DISCOVERED_CONCEPT` | Core가 특정 세계의 비표지 경험 $(x, a, y)$만으로 파라미터와 적용 범위를 추정한 구체적 개념 | World A에서 발견한 구체적 게이트 파라미터 $(w_1, \tau_1, \beta_1)$ (`c_1`), World B에서 발견한 구체적 비선형 투영/잠재 개념 $(u_2, \theta_2)$ (`c_2`), World C에서 `c_1, c_2`를 입력으로 채택해 구성한 합성 개념 `c_3` 및 의존 에지 `(c_1 -> c_3, c_2 -> c_3)`, World D에서 반증된 상위 개념의 개정본 및 선택적 전파 기록 |
| `EVALUATOR_PRIVATE_TRUTH` | 별도 프로세스 평가기(`evaluator.py`, `world.py`)만 보유하고 Core에 절대 전달되지 않는 참값 | `family` 문자열, 잠재 법칙 수식, 변화 시점 $t_{\text{shift}}$, 반증된 가설의 참 방향 $v_1/v_2$, 비관측 교란 변수, 미관측 사분면 지표, `ORACLE_STRUCTURE` 참조 기준선 |
| `CORE_PUBLIC_INTERFACE` | 평가기가 Core와 비교군에 동일하게 제공하는 공개 관측 | 상태 $x \in \mathbb{R}^d$, 행동 $a \in \{0,1,2\}$, 결과 $y \in \mathbb{R}^K$, 공개 메뉴 후보 $(x_j, a_j)$, 공개 수치 목표 명세(`reward_weights`, `horizon`, `target` — `family` 미포함) |

---

## 2. 금지된 누수 및 자동 검증 경계

1. **Zero `family` Parameter Contract:**
   - `p18_wdg02_h009/core.py` 및 `p18_wdg02_h009/rivals.py`의 어떠한 클래스·함수·메서드 시그니처에도 `family` 매개변수나 세계 이름 분기가 존재해서는 안 된다.
   - `test_h009.py`의 AST 검사가 `core.py`와 `rivals.py` 전체를 정적 검사하여 위반 시 즉시 실패한다.
2. **Separate-Process Private Evaluator:**
   - 평가기(`evaluator.py`)는 별도 서브프로세스로 실행되며 stdin/stdout JSON-RPC로 공개 관측과 수치 목표만 반환한다. `core.py`와 `rivals.py`는 `world.py`와 `evaluator.py`를 import할 수 없다(AST 검사 강제).
3. **Zero Hardcoded Target Composition Formulas:**
   - `core.py`에는 특정 세계의 합성 공식(예: `c1 * c2` 고정 템플릿이나 특정 좌표 인덱스)을 하드코딩하지 않는다. Core는 발견된 모든 활성 개념 출력 벡터 $\mathbf{z}$에 대해 일반 다항/이중선형/상태-변조 후보 기저를 생성한 뒤, 미사용 검증 분할(out-of-sample CV)과 BIC 복잡도 페널티를 통과한 항만 선택한다.
4. **Out-of-Sample Split Integrity:**
   - H007/H008 교훈을 계승해 모든 내부 학습/검증 분할은 행동(`a`) 계층화 분할을 사용하며, 채널 불확실성 추정은 반드시 `fit_rows`로만 적합한 out-of-sample 모델로 `val_rows`를 평가한다.
5. **표본 수 공정성 (`H9-A`):**
   - $K$-출력 세계에서 1개 입력 상태 $x_t$에 대해 $K$차원 벡터 $y_t \in \mathbb{R}^K$를 관측하는 것은 정확히 **1개 입력-상태 스텝($n_{\text{post}} = 1$)** 으로 계수하며, 절대 $K$개 표본으로 과대 계수하지 않는다.
6. **주장 수준 엄격 구분 (5단계):**
   - Level 0: 파라미터 적합
   - Level 1: 기존 제공 연산자의 재배선
   - Level 2: **경험에서 학습한 개념의 입력 재사용(합성 개념 형성)** ← 본 연구 `H9-B`의 주요 검증 대상
   - Level 3: **이전 발견이 후속 발견의 원인이 되는 누적 발견** ← 본 연구 `H9-F`의 주요 검증 대상
   - Level 4: 새로운 연산자·과학 원리 자체의 발명 ← **본 연구는 Level 4 발명을 주장하지 않는다.**
