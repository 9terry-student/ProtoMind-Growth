# P18 H011 선험 지식 및 정보 경계 감사 (`PRIOR_AND_LEAKAGE_AUDIT.md`)

- **연구 ID:** `H-P18-H011-ADAPTIVE-CONCEPT-CORE`
- **과학적 상태:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD` / `NOT_INDEPENDENTLY_VERIFIED`

---

## 1. 4-분류 정보 출처 목록 (Section 14)

| 출처 태그 | 정의 | H011 내 구체적 항목 |
|---|---|---|
| `HUMAN_SPECIFIED_PRIOR` | 연구자가 사전에 제공한 계산 구조, 손실 함수, 최적화기, 일반 구조 연산 | 4차원 입력·3개 행동 인터페이스, 소형 PyTorch MLP 슬롯 구조(`Linear->SiLU/Tanh->Linear`), AdamW 최적화기, 희소 게이트 라우팅 연산(L1/엔트로피 정규화 게이트), 쌍대 외적/이중선형 슬롯 조합기, 이분산 가우시안 NLL 손실, 3-멤버 부트스트랩 앙상블, 변화 탐지 절대+OOS 보정 규칙, 버전 스냅샷 보관 구조, 2-스텝 후퇴지평 폐루프 계획기 |
| `EXTERNAL_RESEARCH_AGENT` | 외부 연구 에이전트(Antigravity)가 설계한 실험 프로토콜, 세계 생성기, 비교군, 분석 파이프라인 | Phase 1–5 세계 생성기(`world.py`), 별도 프로세스 평가기(`evaluator.py`), 비교 기준선 구현(`rivals.py`), H010 추가 감사 및 통계 분석(`analyze.py`). **주의:** 동일 연구자(Antigravity)가 학습기와 세계 생성기를 모두 작성했으므로 외부 독립 재현 및 연구자 블라인딩은 `NOT_VERIFIED`다. |
| `PROTOMIND_CORE_GENERATED` | Cold-Start Core가 비표지 경험 $(x, a, y, x')$만으로 형성·갱신한 구체적 지식 | 경험으로 학습된 연속 개념 슬롯 파라미터, 희소 라우팅 가중치 및 신규 슬롯 생성/병합/철회 결정, 경험 기반 기능 의존성 추정치(입력 섭동 민감도 행렬), 반증 시 선택적 슬롯 개정본 및 버전 아카이브, 이분산·앙상블 불확실성 추정치, 능동 탐구 질의 선택, 폐루프 온라인 행동열 |
| `EVALUATOR_ONLY` | 별도 프로세스 평가기만 보유하며 학습기·비교군에 절대 노출되지 않는 참값 | 세계 `family` 문자열, 숨은 법칙 수식, 변화 시점, 참 의존성 마스크(`ORACLE_DEP_DIAGNOSTIC` 전용), 비관측 교란 변수, 미래 정답 $y_{\text{true}}$, 미래 잡음을 미리 아는 오라클(`clairvoyant_oracle`)과 결정론적 법칙만 아는 정보-가능 상한(`info_feasible_oracle`) |

---

## 2. 금지된 누수 및 자동 경계 강제

1. **별도 OS 프로세스 평가기 (`evaluator.py`):** stdin/stdout JSON-RPC로 공개 관측 `(x, a, y, x_next)`, 공개 메뉴, 공개 수치 목표(`x0, target, horizon, action_cost`)만 전달한다.
2. **AST 정적 검사 (`test_h011.py`):** `core.py`와 `rivals.py`는 `world.py`와 `evaluator.py`를 절대 import할 수 없으며, 어떠한 함수·메서드 시그니처에도 `family`, `true_dep`, `shift_time`, `hidden_mask` 등 평가자 전용 매개변수를 받을 수 없다.
3. **사전 잠금 (`EXCHANGE.jsonl`):** 모든 holdout 예측과 온라인 목표 행동은 평가자 채점·전이 전 SHA-256으로 append-only 잠금 기록된다.
4. **기능 보존 검증 계약 (Section 6.3):** 공유 인코더가 변하면 동결 슬롯의 실제 출력도 바뀔 수 있으므로, Phase 3에서는 파라미터 해시 일치만으로 보존을 주장하지 않고 **이전 환경 holdout MSE + 이전 환경 온라인 목표 성공률 + 실제 출력 변화량**을 직접 측정한다.
5. **폐기된 H001–H010 가정 명시:** 고정 RFF 기저, 수동 다항 합성 기저, `1+0.08k` 고정 페널티, `2.5*sigma^2` 상대 탐지, 입력 거리 단독 보류, `.0/.1` 사전 분리 독립 채널, 노드 수 기반 발견 해석을 모두 기본 Core에서 제거했다(H010 Core는 비교 기준선 `H010_FROZEN_CORE`로만 보존).
