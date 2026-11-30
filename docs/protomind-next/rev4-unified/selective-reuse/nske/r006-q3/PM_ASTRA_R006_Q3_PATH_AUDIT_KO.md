# Q3 이전 구조에서 확인한 상태 추론과 갱신 경로

2026-11-30 KST · Research 006 Q1/Q2 동결 연산의 읽기 전용 확인

| 기능 | 확인한 동결 경로 | 실제 경계 |
|---|---|---|
| 불일치 관측 | Rev4 `Unified.query`의 단계별 로그 우도, NSKE `rows_for`와 `absorb`의 UPDATE 손실·control variate | 우도와 예측 손실은 계산한다. 기존 deploy에 변화 감지 경보나 원인 추론을 연결하는 경로는 없다. |
| 잠재 상태 추론 | LC `log_filter`의 2상태 전방 필터, 지원 적합 때의 후방 smoothing, K1 GRU prefix | 전이가 주어진 두 상태에서 posterior를 추론한다. 동결 후보 목록과 차원에서 상태 수나 인과 구조의 자동 출생은 구현돼 있지 않다. |
| 지식 단위별 유효성 | NSKE는 `(G, bin)`별 후보의 상대 위험을 평가하고 `freeze`에서 완성된 ACCEPT/DEFER 및 재사용 선택을 저장한다. | 개별 law lane이나 특정 K1/K2 계수의 결함을 진단하는 것은 이 정책의 범위 밖이다. 유보는 위험 증거의 불확실성을 나타낸다. |
| 제거·갱신 | Rev4 `adapt(S,parent)`가 부모 전달을 제어한다. Q2는 부모 제거·교체·오염·복원을 해당 입력에 적용했다. Q2 D_reset은 관측 경계에서 상태를 독립적으로 초기화한다. | 조작 위치와 실행 시점은 외부 개입 코드가 제공했다. 순차 SRPD의 SELECTOR는 `DECISION`에서 잠겨 TEST 동안 후보 계수·부모를 갱신하는 API가 없다. |
| 원인 불확실성 | K1/K2 posterior 및 혼합 가중치, NSKE의 상대 위험 사후 선택 기준 및 유보 | 이 값의 변수는 예측 후보와 잠재 상태다. 세계의 변화와 내부 지식 오류를 가리키는 별도 상태는 구현돼 있지 않다. |
| 추가 관측 선택 | Q1은 세계가 비적응적으로 발행한 query에 대해 동결 store view를 조회했다. | Q1·Q2 경로에 정보이득을 사용해 다음 관측이나 행동을 요청하는 인터페이스는 없다. |

Q3은 이 공백을 시험하기 위해 기존 G2 T24 Bundle·부모 위에 **새 DEV 보정 계층**을 올렸다. lane별 다섯 잔차 모형의 posterior, 관측 획득 점수, 갱신 기준을 사용한다. Core 판단은 경험 ID 순서를 유지하며 지원 관측이 들어올 때 갱신된다. LOCAL의 변경 대상은 사후확률이 기준을 넘긴 보정 모드다. 연구자의 실제 변경 위치는 평가에서만 사용했다. RESET은 새로 관측된 다섯 행 에피소드 단위로 리셋 후 공통 적합을 적용한다. [구현](controller.py) · [Q2 부모 감사](../r006-q2/PM_ASTRA_R006_Q2_PARENT_PATH_AUDIT_KO.md)

| 출처 | Q3 적용 범위 |
|---|---|
| `HUMAN_SPECIFIED_PRIOR` | W1/W2 세계 법칙과 가중치 아키텍처, 공개 관측 모드, 사전 구조 및 계산 허용 범위 |
| `EXTERNAL_RESEARCH_AGENT` | W/M/U 개입 설계, 대응 강도, 잔차 basis, 베이즈 사전·갱신 문턱, 정보 획득 함수, 평가 사상 |
| `PROTOMIND_CORE_GENERATED` | R41 관측으로 적합한 부모·자식 상태, DEV 보정 계수·posterior·선택한 슬롯과 모드·갱신 revision, RESET의 신규 지식 상태 |
| `EVALUATOR_ONLY` | 영향 위치, 반사실 원인, 법칙 해석, W/M/U의 상태 생성 기록, TEST Y, 판정용 origin 사상 및 집계 |

Core 업데이트 경로에는 현재 관측 trace, 배포 예측, 보관 사전 잔차 잡음 규모와 자체 posterior가 들어간다. 파라미터를 읽는 동결 모델은 final action을 따로 받으며 TEST trace에서는 그 action과 Y를 마스킹한다. World provider와 controller가 같은 프로세스여도 공개 메서드에 새 사실을 순차 인계한다. evaluator NPZ는 채점 단계에서만 읽는다. 이는 어플리케이션 데이터 경계이며 적대적 처리에 대한 OS 격리 검증은 평가 범위에 포함되지 않는다.

OMEGA v4.2 RPI의 제거·교체·정확 복원, 대응 신호가 있는 조건에서만 보인 센서 정렬, 장기 비용 회수 실패를 계승할 비교 축으로 삼는다. Q3의 관측 정렬·깊은 잠재 원인 추론·선택적 인과 수정의 독립 성능은 각각 분리해 다뤄야 한다. [OMEGA v4.2 RPI 결과](../../../../../../research/omega_v42_rpi_neon/RESULTS_KO.md)
