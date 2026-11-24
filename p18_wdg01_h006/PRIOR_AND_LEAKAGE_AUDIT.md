# H006 선험 조건 및 오라클/학습 정보 경계 감사

## 1. 4대 출처 분류 (P18 준수)

| 출처 태그 | H006 내 해당 구성요소 |
|---|---|
| `HUMAN_SPECIFIED_PRIOR` | 3×3×2 수치 입출력 인터페이스, 무작위 Fourier 특징(RFF) + 선형 Ridge 충분통계, 로드리게스 $O(3)$ 파라미터화 + 해석적 그래디언트 `L-BFGS-B` + 정규화 선형 $\mathbb{R}^{3\times 3}$ 정제, 행동별 독립 최소오차 대응, 적합/검증 분할 라우팅 및 보류 규칙, `PRETRAINED_NEURAL` MLP+도메인 어댑터 구조 |
| `EXTERNAL_RESEARCH_AGENT` | H006 실험 프로토콜, 8개 주 세계 구조 + 2개 W4 보조 구조 설계, 반사실적 절제 및 비교 계약 설계 |
| `PROTOMIND_CORE_GENERATED` | Cold-Start 상태에서 A/B 경험으로 적합한 충분통계 가중치, C 경험에서 스스로 추정한 연속/선형 매핑 $(\hat{M}, \hat{\alpha})$, 능동 메뉴 질문 선택, 적합/검증 분할에 기반한 라우팅 승인·거절·보류 결정 |
| `EVALUATOR_ONLY` | 비공개 `World` 물리 메커니즘, 실제 회전 행렬 $Q$·행동 별칭 $\alpha$·숨은 잠재 변수·W4 변화 시점, `ORACLE_MAP_FULL` / `ORACLE_MAP_BLOCK` / `ORACLE_SENSOR_ONLY` / `ORACLE_ACTION_ONLY` 진단 상한, 정답 holdout 응답 및 목표 오라클 최적값 |

## 2. 오라클 매핑 비유출(Zero-Leakage) 아키텍처

1. **별도 프로세스 분리:** `evaluator.py`는 독립 OS 프로세스(별도 PID)로 실행되며, `core.py`, `neural.py`, `study.py`는 `world.py`와 `evaluator.py`를 절대 import하지 않는다(자동 AST 테스트로 검증).
2. **예측 선잠금(Prospective Lock):** C00 예측은 첫 수동 관측 및 첫 메뉴 질의 전에 SHA-256으로 봉인되며, C12/C18/C24 역시 해당 단계 관측 직후 다음 행동 전에 봉인된다.
3. **평가자 내부 전용 `oracle_diagnose`:**
   - 정답 매핑 $(M_{\text{true}}, \alpha_{\text{true}})$은 Core의 질문 생성, 매핑 학습, 모델 선택, 목표 계획 중 **어느 시점에도** 학습기 프로세스로 전송되지 않는다.
   - Core가 C24 예측과 모든 실제 목표를 봉인한 **이후**, `study.py`가 봉인된 Core의 A/B 캡슐과 C 로컬 모델 스냅샷을 평가자 프로세스에 전달하면, **평가자 프로세스 내부에서만** 정답 매핑을 적용한 `ORACLE_MAP_FULL`, `ORACLE_MAP_BLOCK`, `ORACLE_SENSOR_ONLY`, `ORACLE_ACTION_ONLY` 예측과 목표를 진단 채점한다.
4. **잔존 환경 경계 한계 (정직한 공개):** 학습기와 평가기는 별도 프로세스이지만 동일 호스트 OS 계정과 파일시스템을 공유한다. 독립 제3자(Codex) 재현 검증 전까지 `NOT_INDEPENDENTLY_VERIFIED`로 표기한다.
