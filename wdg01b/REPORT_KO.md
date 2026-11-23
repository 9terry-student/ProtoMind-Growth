# WDG-01a 증거 감사와 WDG-01b 실제 Core 개발 결과

**판정** `WDG01A_EVIDENCE_VERIFIED` · `WDG01A_DEVELOPMENT_ONLY` · `CORE_INTERFACE_IMPLEMENTED` · `CORE_ORIGIN_ATTESTED` · `WDG01B_DEVELOPMENT_TESTED` · `CORE_QUESTION_CAUSAL_VALUE_FALSIFIED` · `CORE_DISCOVERY_UNVERIFIED` · `SCIENTIFIC_HOLD`

`CORE_ORIGIN_ATTESTED`는 고정 문법 안에서 실제 InquiryCore가 관측으로 만든 구체적 질문의 실행 출처에 한정한다. `CORE_QUESTION_CAUSAL_VALUE_FALSIFIED`는 사전등록된 개발 기준에 대한 판정이다. WDG-01b 공식 확증과 WDG-01c는 `NOT_EXECUTED`다.

## G0 운영과 WDG-01a 원시 증거

- 운영 `research/antigravity-autonomous`는 `1d9465c2`이며 작업 트리는 깨끗하다. `cc-4d8c5e2aeb3f`는 `WAIT_RESOURCE`이고 Kaggle Replay의 `time_budget` 실패는 계속 보류다. 현재 커서에는 Director·교정 Director·Executor 완료 영수증이 있으며 Critic dispatch와 활성 CPU 리스는 관측되지 않았다. `cc-ff7c685ee376`의 `UNKNOWN_OUTCOME`은 격리 상태다.
- ResearchMemory는 Continuous CPU rev 194, 공식 rev 23이다. SQLite는 404행이며 JSONL 403행은 검증된 접두부다. 레거시 SQLite와 JSONL 152행은 일치한다. 완료 194건 중 외부 방법론 191건, 고정 Core 개입 3건이며 3건 모두 당시 사전 기준에서 반증됐다. 공식 E0·Cycle 15 V1, 확인 시드와 원본 슬롯, 모듈 파일, 리스·원격 제출, 5분 예약 작업, Drive/Git 발행본을 작업 전후 읽기 전용으로 대조했다. 원장, 커서와 보호 자산의 동일성이 확인됐다. [운영 이전 캡처](evidence/operations_before.json) · [작업 전후 무변경 대조](evidence/operating_invariance.json)
- `374dfab`의 원시 JSON 8개를 커밋 바이트 및 원본 보존본과 대조했다. 두 실행의 SQLite 체인, 관측, 선행 예측 락, 결과 HMAC과 판정이 일치했다. 시드 변화 중복과 가역 센서 변환을 따로 확인했고, 세계 8개의 의존 구조는 5종이었다. 경쟁 예측 실패와 거짓 통합 기각이 원장에 남아 있다. 01a A–G 전체 재실행은 생략했다. [Phase A 읽기 전용 검증](evidence/phase_a.json)
- 원래 유출 시험 10건은 데이터·프롬프트·교사·보상·초기화·메모리·손실·평가의 8개 투입 경로와 미등록 채널·공개 형식 위장을 다룬다. 별도 음성 시험에서는 생성·학습 역할과 동일한 샌드박스 설정의 probe가 평가 전용 경로를 읽지 못했고, 읽기 전용으로 제공한 canary에 쓰지 못했다. 서로 다른 네임스페이스를 관측했고 필수 마운트가 없으면 실행이 차단됐다. 이 검증은 호스트 진행자와 런타임을 신뢰하는 로컬 파일·프로세스 경계에 한정한다. 숫자 관측에 의미상 정답을 은닉하는 경우는 검증 범위 밖이다. [격리 시도 상세](evidence/phase_a.json)

## 거버넌스와 실제 Core 연결

`governance_readback` · AI-Edison · `WDG-GOV-2026-11-23-v1` · 거버넌스 기준 `e3f5a343` · 헌장/마스터플랜 바이트 SHA-256 `2552c63c30867a5ed0f13536072856b6019205f78c318618a581e76a9472a1ed`. WDG-01a 계약, 헌장 P01~P18, 독립 평가 및 실행 경계 문서와 연구 원장을 이번 작업의 근거로 사용했다. 공식 자산과 보호 커서는 위와 같다. 실험의 H1/H0와 환경 설계는 `EXTERNAL_RESEARCH_AGENT`다. Core가 실제 평가에서 산출한 질문은 아래의 제한된 출처를 갖는다. [읽은 경로와 해시](evidence/operations_before.json)

| 대상 | 실제 기능과 선험 구조 | 이번 연결 |
| --- | --- | --- |
| AI-Edison InquiryCore | 수치 센서, pooled 잔차와 외부 설계 임계값 문법. 개별 임계값·지지 관측·경쟁 예측·질문 점수는 실행 중 내부 상태에서 나온다. `prepare`, `act`, `observe`, `checkpoint`를 사용한다. | Git `1d9465c2`의 `e0_inquiry_core.py`를 바이트 그대로 복제했다. 종전 운영 파일의 SHA와 달라 보이는 차이는 Windows CRLF다. 버전 고정 복제와 실제 실행 바이너리 SHA를 기록했다. |
| P18 H002 `718ccbdb` | `begin`은 두 비교 모델을 학습시킨다. `propose_question`과 `choose_probe`는 예측 불일치와 행동 희소성을 사용한다. 후자는 평가 프로토콜이 공급한 관측 후보 풀 안에서 상태·행동을 선택한다. `ConceptLedger`는 revision 의존성을 제공한다. | 읽기 전용 검토. 이 어댑터 구현과 실행은 `NOT_IMPLEMENTED`. |
| Track B `e21fa5bb` | `Learner.observe`, `predict`, `rollout_sequences`, `snapshot`, 수치 목표 기반 `planner.choose`. 관계 표현과 계획에 대한 개입 경로가 있다. 자생 질문은 현재 검토한 인터페이스에서 `NOT_IMPLEMENTED`. | 읽기 전용 검토. 01b 어댑터 실행은 `NOT_IMPLEMENTED`. |

[InquiryCore 원본](https://github.com/9terry-student/ProtoMind-Growth/blob/1d9465c28b70e0e84b224202130521eb5edaf9fd/pm_autonomous/e0_inquiry_core.py) · [P18 H002 질문 정책](https://github.com/9terry-student/ProtoMind-Growth/blob/718ccbdbcbf89ead4a29f5ce1bbdf714dceaefd8/p18_open_concept_h002/question_policy.py) · [Track B 계획 구현](https://github.com/9terry-student/ProtoMind-Growth/blob/e21fa5bb02816df5dd2ea6eb4d9927078783ddac/track_b_v101/planner.py)

[타입 계약](protocol.py)과 [실행 어댑터](core_role.py)는 초기화, 관측, 질문 생성, 경쟁 설명, 행동, 사전 예측, 후속 갱신, 지식 revision 및 원시 추적을 제공한다. Core는 빈 수치 상태로 시작했다. 고정 문법 내부에서 표본으로 경쟁 예측이 만들어지는 경로를 연결했다. 열린 문법·새 연구 목표 생성, 장기 기억 보존, 독립 세계 간 지식 재사용은 `NOT_IMPLEMENTED`다.

## WDG-01b 사전등록과 결과

사전등록 커밋은 `75b564ec37967009d8deccd5447e568855e4f9d8`다. Core·기준선·생성기·평가기 소스, 선험 조건, 개발 시드, 정보 경계, 효과 하한과 예산을 고정했다. 01a 세계 다섯 개와 조건부 평균이 0.5인 독립 잡음 Null 하나를 사용했다. 각 실험군은 같은 세계에서 공통 1단계 준비 8회와 적응 행동 12회를 받았다. 전이 후 새 규칙을 가르치는 교사·보상과 평가 시드는 Core 입력에서 빠졌다. 홀드아웃은 16개의 미경험 다단계 행동열이다. 예측 전체를 먼저 파일에 고정한 후 별도 평가기 역할에서 결과를 생성했다. 한 세계의 여러 질문과 개입은 반복 측정이다. 두 경쟁 세계의 대응 비교를 묶어 정보가 있는 세 비교 단위의 동일 가중 평균을 보고한다. [사전등록](preregistered.json) · [설계](design.json)

| 실험군 | 홀드아웃 손실 ↓ | 경쟁 세계 동시 정답률 |
| --- | ---: | ---: |
| CORE_SELF_QUESTION | 0.13901 | 50% |
| ACTION_ONLY | 0.15625 | 50% |
| QUESTION_REMOVED | 0.54167 | 0% |
| QUESTION_REPLACED | 0.54167 | 0% |
| RANDOM | 0.18143 | 40% |
| STRONG_GENERAL_LEARNER | 0.08724 | 50% |
| EXTERNAL_QUESTION | 0.19213 | 40% |

- **실행 출처** · 실행별 후보 121개, 실제 사용 질문 43개가 있었다. 원시 관측, 질문 전 내부 상태와 revision, 질문 시점·점수·경쟁 예측, 행동, 갱신 및 다음 상태를 고정 Core 바이트에서 다시 계산했다. 43건 중 같은 상태에서 질문 제거로 행동이 달라진 건은 27건이다. 18건은 질문 직후의 홀드아웃 손실이 줄지 않았다. 이 후자는 사후 점수 변화이며 질문 한 건의 독립적인 인과 효과로 해석하지 않는다.
- **반증** · ACTION_ONLY 대비 예측 개선은 0.01724로 하한 0.025에 미달했다. 경쟁 기제 동시 정답률은 10개 구별 사례 중 양쪽 모두 5개로 같았다. 잡음 Null에서 Core는 적응 12회 모두 질문을 사용하고 거짓 규칙 2개를 등록했다. ACTION_ONLY는 거짓 규칙 1개를 등록했다. 7개 개발 기준 중 3개가 실패했다. 일반 예측 기준선의 손실은 자기 질문군보다 낮았다.
- **비용과 범위** · 행동·관측 예산과 CPU·RSS 상한을 동일하게 적용했다. 측정된 적응 CPU는 자기 질문군 평균 8.812 ms/에피소드, ACTION_ONLY 4.541 ms/에피소드였다. 자기 질문군의 수치에는 동일 상태 대조 추적 비용도 포함된다. 정확한 계산량 매칭이 검증되지 않아 관측된 차이에서 계산 비용 효과를 분리할 수 없다. 준비 경험은 작은 상태·행동 공간을 모두 포함한다. 독립 확증에서 완전한 한 단계 사전 포화를 별도 요인으로 다뤄야 한다. 음성 대조에서 관측-행동 예측은 측정했으며 세계 사이 통합 제안은 실행하지 않았다.

## 재현과 자원

Primary와 같은 개발 시드 Replay는 각각 42 에피소드를 실행했고, 원시 관측·행동·질문·지식 갱신·예측·정답·판정이 동일했다. 시각에 결합된 예측 봉인은 각 실행에 따로 남겼다. 초기 검증 스크립트는 종료된 프로세스의 네임스페이스 번호가 재사용되지 않는다고 가정해 실패했다. 커널이 번호를 재사용할 수 있음을 반영해 검증 조건을 바로잡았다. 학습기와 평가기가 동시에 존재할 때의 분리 검사는 실행기에 유지했고 두 실험의 데이터와 판정을 보존했다. 차단 확인용 비공개 필드를 Core RPC로 보내면 초기화 전에 실패했다.

두 실행의 합계는 학습기 CPU 4.465초, 평가기 CPU 0.955초, 벽시계 9.705초다. 최대 단일 역할 RSS는 28,876 KiB였다. 별도 Codex 역할 호출과 해당 실험 토큰 사용량은 0이며, 이 대화의 에이전트 토큰 총계는 검증 가능한 영수증을 찾지 못해 `UNVERIFIED`다. Kaggle 개발 제출, 유료 자원 및 공식 확증 시드 사용은 각각 0이다. [검증 결과](evidence/verification.json) · [Primary 상세 수치](evidence/primary_summary.json) · [Primary 원시 결과](evidence/primary_raw.json.gz) · [Replay 원시 결과](evidence/replay_raw.json.gz)

## 다음 독립 검증의 진입 조건

사전등록된 새 세계 단위와 외부에 보관한 예측 앵커를 사용한다. 부분 관측용 이력과 잡음에 대한 보류 기준을 먼저 고정한다. 동일 학습기를 사용해 순수 행동 선택에 질문 생성 연산만큼의 계산을 배정하고, 계측 비용을 별도 측정한다. 미경험 상태·센서 변환에서도 질문을 쓰는 경우가 보류 없이 유익한지 검증하며, 원래 지식 보존과 거짓 규칙 상한을 함께 본다. 이 조건을 충족하기 전 WDG-01c를 과학적으로 진입시키지 않는다.
