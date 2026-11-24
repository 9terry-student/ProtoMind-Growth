# WDG-01c0 동일 Core 지식 보존과 전이 개발

2026-11-24 KST · `DEVELOPMENT_ONLY` · `SCIENTIFIC_HOLD` · `WDG01C_NOT_READY`

P18 H004는 같은 법칙의 새 예제에서 A 학습의 초기 재사용 이득을 보였다. B 학습 후 A의 예측 오차가 보존 기준을 넘었고, 센서와 행동을 함께 바꾸면 초기 예측 이득이 사라졌다. Track B는 같은 법칙의 새 문맥에서 새 Core보다 목표를 잘 달성했으나, A에서 배운 관계 블록을 차단한 사전등록 대조군도 같은 성과를 냈다. 재매핑 조건에서 A 경험을 이어받은 Track B가 새 Core보다 목표 3개를 더 놓쳤다.

## 기준선 및 보호

| 검증 기준 | SHA |
| --- | --- |
| Multi-Core Adapter `development/wdg-multicore-adapters-20261124` | `3268440eff540445f9ad5ec513f3c38ffe2df70b` |
| P18 H004 `research/ag-p18-h004-voi-counterfactual` | `6222d4264f450fc1c672ac9f894758eed17b320d` |
| Track B v0.10.10 `research/ag-blind-compositional-v1010` | `e21fa5bb02816df5dd2ea6eb4d9927078783ddac` |
| AI-Edison 운영 `research/antigravity-autonomous` | `1d9465c28b70e0e84b224202130521eb5edaf9fd` |
| WDG-01c0 격리 브랜치의 실행 사전등록 v2 | `693531ea6913adf739aa707530c03be35f9eb860` |

P18 H005 `ad380f25`, Track B Inquiry-003 `f1718a7c`와 Inquiry-004 `3f96c444`는 별도의 후속 브랜치다. 로컬 H006은 확인 시 H005 SHA 위에 미추적 개발 파일이 있었다. 이번 실험은 지정된 두 Core의 동결 복제본을 사용했다. 이전 WDG-01a `DEVELOPMENT_ONLY`, WDG-01b `CORE_QUESTION_CAUSAL_VALUE_FALSIFIED`, Multi-Core `DEVELOPMENT_ONLY`, H004 `SCIENTIFIC_HOLD`, Track B 독립 확증 미완료 및 WDG-01c 공식 확증 `NOT_EXECUTED`는 그대로 유효하다.

`governance_readback` · AI-Edison · 문서 기준 `WDG-GOV-2026-11-23-v1` · 헌장 P01~P18 SHA-256 `2552c63c30867a5ed0f13536072856b6019205f78c318618a581e76a9472a1ed`. AGENTS, 헌장과 마스터플랜, 거버넌스 전체, AI-Edison MANDATE, Continuous CPU와 Codex runbook, Multi-Core 보고서 및 WDG-01c 준비 계약을 참조했다. [경로와 바이트 해시](evidence/governance.json)

운영 `cc-4d8c5e2aeb3f`는 `WAIT_RESOURCE`다. 기존 Kaggle Replay는 `time_budget`이며 검증 영수증이 없다. `UNKNOWN_OUTCOME` 격리, CPU 리스, 역할 완료 증거, 5분 예약 설정, E0·Cycle 15·확증 시드가 보호됐다. Continuous CPU rev 194와 공식 rev 23, 두 SQLite 원장, JSONL 미러, 운영 SHA와 모듈, 커서·발행본이 작업 전후 일치했다. Continuous CPU JSONL 403행은 SQLite 404행의 검증된 접두부다. Kaggle 제출과 운영 배포는 0건이다. [읽기 전용 운영 대조](evidence/operations.json)

## 기존 증거와 출처 계약

Drive 파일 ID `1ucV-y750Amd6WSFBHl6_Tq34ysM0j9_D`, 크기 241,683바이트. Drive API 내려받기와 Desktop 보존본의 SHA-256은 `71a1625f87479c9fc45c5c9b342cc623ee07eba810997b862c5f435f9609b06d`로 일치한다. ZIP 내부 매니페스트 78개가 일치했고, 해당 Git 객체는 71개 바이트 일치와 7개 CRLF/LF만 다른 파일이었다. 원 배포본과 이전 원시 영수증을 그대로 보존했다. [보존 대조 영수증](evidence/multicore_custody.json) · [기존 Drive 보존본](https://drive.google.com/file/d/1ucV-y750Amd6WSFBHl6_Tq34ysM0j9_D/view)

기존 `p18_adapter.py`는 정책과 학습 여부에 관계없이 두 모델의 예측과 추적에 `hypothesis_origin=PROTOMIND_CORE_GENERATED`를 할당했다. 새 계약 v2에서는 테스트 가설을 `EXTERNAL_RESEARCH_AGENT`, 경쟁 모델의 형식·아키텍처를 `HUMAN_SPECIFIED_PRIOR`, 학습된 모델의 출력은 관측 revision과 함께 Core 출력으로 기록하고, 미학습 출력의 지식 출처는 `UNVERIFIED`로 둔다. 메뉴 선택이 실행되면 실제 정책의 선택 출처를 기록한다. 이번 실행 자체는 고정된 훈련 행동과 원본 `goal_plan`을 사용했고 P18 질문 선택 실험을 반복하지 않았다. Core가 새로 구성한 과학 이론은 `NOT_IMPLEMENTED`다. Track B `propose_question`도 `NOT_IMPLEMENTED`다. [v2 계약](provenance.py)

## 평가 경계 및 연속성

기존 AST 감사와 import guard를 유지했고 새 학습기 소스에는 평가기 모듈 import가 없다. 새 실행에서 `python -IBu` 역할별 Bubblewrap 네임스페이스를 사용했다. learner에는 선택한 learner vendor와 읽기 전용 소스·CPU 런타임만 제공했다. 직접 파일 읽기, `/proc/1/root` 경유 키 탐색, 소스 쓰기, 금지 import, 외부 IPv4 경로가 차단되거나 부재했다. evaluator만 키 파일과 private world 코드에 접근했다. 체크포인트의 키 표식 스캔, 잘린 체크포인트 거부, 변조 봉인과 HMAC 거부를 실행했다. 검증 범위는 제공한 파일·네트워크·프로세스 경계와 테스트한 입출력이다. 신뢰한 호스트·런타임과 의미적으로 위조된 정상 수치 입력은 범위 밖이다.

- **P18** · 원본 Learner/Adam과 공유·독립 예측기를 유지했다. A calibration 64행 후 동일 객체에서 B 피드백 8행을 추가해 상태 revision **1→9**를 확인했다. 공유·독립 모델과 원본 계획 경로의 숫자를 저장했고, 사전등록 측정은 공유 모델을 사용했다.
- **Track B** · CrossAxisLearner의 원본 `observe`, `predict`, `rollout_sequences`, `planner.choose`, `budget`을 사용했다. A 24개 에피소드 후 동일 객체에서 B 8개를 갱신해 revision **24→32**를 확인했다. 수립한 계획의 첫 행동은 원본 planner 선택과 일치했고, 별도 evaluator가 그 계획을 물리 세계에서 실행했다. A의 관계 블록 10은 세 조건에서 유지됐다.
- **복원 출처** · 두 트랙 모두 `ADAPTER_FULL_STATE_RESTORE`의 별도 객체에서 A 종료 상태와 예측·계획이 일치했다. 학습 이력, 가중치·옵티마이저·난수 상태는 샌드박스 임시 체크포인트로 봉인했다. 발행본에는 체크포인트와 상태의 해시를 남겼다. 이번 복원 probe는 즉시 예측과 계획을 검증했고, 본 A→B 갱신은 계속 살아 있던 동일 객체에서 실행했다. `NATIVE_CHECKPOINT_RESTORE`는 두 Core 모두 `NOT_IMPLEMENTED`다.

## 사전등록과 결과

같은 법칙 조건, 평가기만 센서·행동 대응을 아는 가역 변환 조건, 검정 대상인 작동 법칙/관계를 제거한 음성 조건을 설정했다. P18 A/B는 수치 문맥·노이즈를 별도 생성했다. Track B 공유 조건은 E2 법칙을 고정하고 미경험 ABC 문맥과 리셋에서 시험했다. 공통 관측과 개입 예산을 사용했고 B 학습 피드백을 보내기 전에 모든 B 사전 예측을 봉인했다. 목표는 사전에 주고 그 실제 결과는 학습에 되먹이지 않았다. 세계 조건은 트랙마다 하나의 고정 법칙 계보에 속한다. 목표·관측·Replay를 독립 세계로 집계하지 않았다. [사전등록 조건과 판정선](design.json) · [코드와 런타임 해시](frozen.json)

재사용 차단군은 같은 A 학습 상태와 B 증거를 유지하며 예측·계획 시점에만 P18의 A 파라미터 변화량 또는 Track B의 A 관계 블록을 일시적으로 차단했다. Track B의 기본 동역학과 축간 결합은 양쪽에 남았다. `FRESH_CORE`는 대응 초기화에서 B만 학습했다. `SEPARATE_MODELS`는 동일한 B 경로를 사용하고 A 모델을 따로 동결했다. 강한 일반 신경망은 재사용군과 같은 A/B 데이터를 받았다. 실행 시간과 단일 역할 RSS 한도를 확인했고 실측 CPU를 개별 기록했다. 차단 상태에서 다시 학습하는 경로는 `NOT_EXECUTED`다.

| 트랙·조건 | B 사전 예측 손실 재사용 / 차단 / 신규 | B 사전 실제 목표 성공 재사용 / 차단 / 신규 | B 후 A 손실 변화 |
| --- | ---: | ---: | ---: |
| P18 공유 | .0983 / .5290 / .5290 | 100% / 62.5% / 62.5% | +.0484 |
| P18 재매핑 | 1.1148 / .5711 / .5711 | 62.5% / 12.5% / 12.5% | +.0986 |
| P18 음성 | 1.0186 / .4967 / .4967 | 40% / 20% / 20% | +.1253 |
| Track B 공유 | .00260 / .00260 / .18139 | 6/6 / 6/6 / 3/6 | −.00775 |
| Track B 재매핑 | .44466 / .44406 / .54813 | 1/6 / 1/6 / 4/6 | +.13336 |
| Track B 음성 | .00086 / .00086 / .18211 | 6/6 / 6/6 / 3/6 | −.01448 |

- **P18-T1/T2/T3** · 공유 조건의 B 사전 손실은 차단과 신규 대비 각각 약 .4306 개선됐고, 공유 조건의 일반 신경망은 .1685였다. B 갱신 후 공유 조건에서는 재사용 .1542, 신규 .4043, 일반 신경망 .1358이었다. A 재측정은 .1460→.1944로 보존 손실 한도 +.025를 넘었다. 재매핑·음성에서 사전 예측 이득은 반증됐다. 음성에서 사전 예측 손실은 차단군보다 .5219 높았지만 실제 목표 성공에 대한 짝지은 피해는 관측되지 않았다.
- **Track B B-T1/T2/T3** · 새 문맥에서 신규보다 목표 3개를 더 달성했다. 관계 블록 10을 차단해도 공유·음성 목표 성공이 같아서 관계 고유의 인과 이득 기준은 미달했다. 재매핑에서는 새 Core의 성공 사례 3개를 놓쳤고 그 차이는 관계 블록 차단으로 해소되지 않았다. 전체 A 상태를 이어받은 경로에서 실제 전이 피해가 관측됐다. 공유 조건의 A 예측 손실은 .01603→.00828로 줄었고 재매핑 후에는 .14940으로 높아졌다. 음성 B에서 기존 블록 차단 대비 실제 계획 피해는 관측되지 않았다.
- **미지원** · `NATIVE_ALIGNMENT_NOT_IMPLEMENTED`, `UNIFICATION_REFUSAL_NOT_IMPLEMENTED`. 이진·수치 세계의 트랙 통합, 원인 설명 생성, 지식 재사용 후 자생적 후속 탐구와 WDG-01c 공식 A/B→C 확증은 `NOT_EXECUTED`다.

## 재현, 비용과 판정

Primary/Replay의 사전 예측 내용, 학습 입력, 결과, 최종 상태를 대조했다. 예측 락과 평가 영수증 시각·시도 ID는 각 실행별로 보존했고 외부에 발행한 원시 압축본에는 비밀키를 제외했다. 최초 v1에서 Track B 일반 신경망 대조군에 희소 rollout을 호출해 실패했다. 실패와 완료된 v1 P18 기록을 보존했다. v2에는 원본 신경망 단일 단계 예측을 이어 붙인 대조군과 일치하는 A 데이터 노출을 사전에 고정했다. WSL 준비 시 외부에서 관리되는 Python에 대한 패키지 설치가 거부되어 격리 venv로 전환했으며, 호스트를 가리키는 런타임 심볼릭 링크는 독립 마운트에서 실제 파일 복제본으로 교체했다. [요약과 CPU·RSS](evidence/summary.json) · [Primary 원시 봉인·관측](evidence/primary_raw.json.gz) · [Replay 원시 봉인·관측](evidence/replay_raw.json.gz) · [v1 보존 자료](evidence/v1_preserved.json.gz)

실행별 조건 여섯 개이며 각 조건에서 P18 재사용군 72 관측/행동, Track B 재사용군 384 전이/행동의 학습 예산을 사용했다. 목표 실행은 별도 검증 예산이다. 역할 CPU 합계는 Primary 40.421초, Replay 53.020초였다. 최대 단일 역할 RSS는 322,976 KiB였다. 유료·원격 계산 사용은 0이다.

판정은 `MULTICORE_EVIDENCE_PRESERVED`, `PROVENANCE_CONTRACT_AUDITED`, `INSTANCE_CONTINUITY_VERIFIED`, `P18_NATIVE_TRANSFER_TESTED`, `TRACK_B_NATIVE_TRANSFER_TESTED`다. `KNOWLEDGE_REUSE_GAIN_SUPPORTED_DEV`는 P18 공유 조건의 초기 국소 효과에 해당한다. 두 트랙 모두 보존과 변환을 포함하는 요구를 충족하지 못했고 관계 블록 고유의 이득도 기준에 미달했다. `KNOWLEDGE_REUSE_GAIN_FALSIFIED_DEV` 및 `FALSE_TRANSFER_HARM_OBSERVED`의 범위를 위 표와 반증 항목에 명시했다. 전체 판정은 `WDG01C_NOT_READY`, `CORE_DISCOVERY_UNVERIFIED`, `DEVELOPMENT_ONLY`, `SCIENTIFIC_HOLD`다.

다음 독립 시험은 새 법칙을 독립 표집하고, P18에서 B 갱신 후 A 예측 보존과 재매핑을 공동 판정한다. Track B는 실제로 A 관계가 필요한 목표를 evaluator 측에서 사전 적격화하고, 관계 블록 차단과 기본 동역학 차단을 대응시키며, 잘못된 재사용이 생긴 경우 계획 피해를 각각 평가한다.
