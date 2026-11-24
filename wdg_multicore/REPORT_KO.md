# ProtoMind-Growth AI-Edison — P18·Track B 독립 Core 어댑터 및 공통 과학 평가 계약 개발 보고서

**판정**: `MULTICORE_CONTRACT_IMPLEMENTED` · `P18_ADAPTER_VERIFIED` · `TRACK_B_ADAPTER_VERIFIED` · `CORE_PROVENANCE_PRESERVED` · `KNOWLEDGE_STATE_REPLAY_VERIFIED` · `EVALUATION_ISOLATION_VERIFIED` · `SHARED_WORLD_INCOMPATIBLE` · `WDG01C_NOT_EXECUTED` · `CORE_DISCOVERY_UNVERIFIED` · `DEVELOPMENT_ONLY` · `SCIENTIFIC_HOLD`

**작성일**: 2026-11-24 KST · **개발 브랜치**: `development/wdg-multicore-adapters-20261124` (기반: WDG-01b `17dedf592f1cbe4717dda9108a90434dfd4d6e54`)

> **보존된 이전 과학 판정**: WDG-01b 최종 개발 커밋 `17dedf592f1cbe4717dda9108a90434dfd4d6e54` (사전등록 `75b564ec37967009d8deccd5447e568855e4f9d8`)의 확정 개발 판정 `CORE_QUESTION_CAUSAL_VALUE_FALSIFIED`는 소급 변경·재해석하지 않고 원형 그대로 보존한다. 이번 작업은 Core의 자율 과학 발견 성공을 입증하는 실험이 아니라, 서로 다른 Core를 원본 알고리즘 변경 없이 독립 평가·비교·검증할 수 있는 계측 인프라 개발이다.

---

## 1. 실제 읽은 P18·Track B·AI-Edison 최신 코드 및 SHA

| 트랙 / 브랜치 | 확인된 최신 HEAD SHA | 커밋 시각 (KST) | 과학적 위치 구분 |
| --- | --- | --- | --- |
| **P18 H004** (`research/ag-p18-h004-voi-counterfactual`) | `6222d4264f450fc1c672ac9f894758eed17b320d` | 2026-11-23 20:00:38 | P18 최신 개발 기준선 (`DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`, 어댑터 연결 대상) |
| P18 H003 (`research/ag-p18-h003-question-value`) | `3d456c871039693c42d1f730d977515320559ffe` | 2026-11-23 19:28:48 | 계보·회귀 참조 (`p18_open_concept_h003/learner.py`) |
| P18 H002 (`research/p18-open-concept-h002-active-questions-20261123`) | `718ccbdbcbf89ead4a29f5ce1bbdf714dceaefd8` | 2026-11-23 17:23:42 | `SharedRepresentation`·`IndependentPredictor` 계승 원천 (`ConceptLedger`는 H004 미사용) |
| **Track B v0.10.10** (`research/ag-blind-compositional-v1010`) | `e21fa5bb02816df5dd2ea6eb4d9927078783ddac` | 2026-11-23 14:19:44 | Track B 검증 대상 기준선 (`DEVELOPMENT_ONLY / HOLD`, 어댑터 연결 대상) |
| Track B 탐색 파일럿 (`development/track-b-world-discovery-inquiry-20261123`) | `2848aa0f0b74c80463193e549aabb0ec2387641b` | 2026-11-23 19:25:05 | 신규 탐색 브랜치 (`H-B-OPEN-WORLD-001`, `DEVELOPMENT_INCONCLUSIVE` — v0.10.10 기준선과 구분) |
| Track B 탐색 후속 (`development/track-b-inquiry-002-20261123`) | `727d744a8503bad6e6f421d97c2bf7933e679956` | 2026-11-23 19:56:49 | 신규 탐색 브랜치 (`H-B-INQUIRY-002`, `DEVELOPMENT_INCONCLUSIVE` — 최신 날짜만으로 우위 미판정) |
| AI-Edison 운영 (`research/antigravity-autonomous`) | `1d9465c28b70e0e84b224202130521eb5edaf9fd` | 2026-11-23 14:29:09 | 보호된 운영 브랜치 (무변경) |
| WDG-01a (`development/wdg-01a-independent-evaluator`) | `374dfaba9385448d93839b694869df664943c04c` | 2026-11-23 19:24:45 | 독립 평가기/예측 봉인 기반 (무변경) |
| WDG-01b (`development/wdg-01b-core-inquiry`) | `17dedf592f1cbe4717dda9108a90434dfd4d6e54` | 2026-11-23 19:50:36 | 본 개발 브랜치의 분기 원점 (`wdg01a/`, `wdg01b/` 무변경) |

원본 코드는 학습기 전용과 평가기 전용 디렉터리로 물리 분리해 바이트 동일(`byte_exact_match=true`) 복제했으며, 전체 파일별 SHA-256과 의존성 목록을 `wdg_multicore/evidence/VENDOR_MANIFEST.json`에 기록했다.
- `p18_h004_learner` (5개 파일): `295c7d6ded75a692af71a668bd46cab06f35a0cc17d5111fd4efa55e610b880c`
- `p18_h004_evaluator` (4개 파일): `f512101dd47ef7a11259d2138f26166b9f79a40ab70c1f1e889ca3f5cfa628c3`
- `track_b_v1010_learner` (31개 파일): `a195234180ef55e04bf73b0db01407ad7ed0fba42a6a60074b743cf5b3b3ab41`
- `track_b_v1010_evaluator` (19개 파일): `ff5cfd76c9020e5db39fd8a51d1416e2aeddabae88a2999a449d1291747d55de`

---

## 2. 기존 운영 상태 및 보호 자산 확인

- **활성 Continuous CPU 사이클**: `cc-4d8c5e2aeb3f` — `status=WAIT_RESOURCE`, `running=false`, 사유 `WAIT_RESOURCE:remote worker ended without verified evidence (time_budget)`. 실행 중인 Python 자율 연구 프로세스 0건.
- **Director·Executor·Critic 호출**: `cc-4d8c5e2aeb3f`에 `director/attempt-01`, `director-repair-1/attempt-01`, `executor/attempt-01` 완료. `critic` 미호출.
- **Kaggle Primary/Replay 및 미확정 제출**: `WORKER-2-primary.json` 및 `REMOTE_CPU_RECOVERY.json` 존재, `WORKER-2-replay.json` 및 `COMPLETED.json` 부재(Replay `time_budget` 보류). 이전 격리 건 `cc-ff7c685ee376`(memory rev 165) 유지.
- **ResourceBroker 리스**: `C:\pm-ag-workspace\broker\ledger\leases.sqlite` (`ok`, 315 RELEASED / 활성 0), `C:\research-resource-broker\ledger\leases.sqlite` (`ok`, 30 RELEASED / 활성 0).
- **ResearchMemory 및 원장 무결성**: Continuous CPU rev `194` (완료 194, `events.sqlite` 404행 `ok`, `events_snapshot.jsonl` 403행 invalid 0); 주 자율 연구 rev `23` (완료 17, `events.sqlite` 152행 `ok`, `events_snapshot.jsonl` 152행 invalid 0).
- **공식 E0·Cycle 15 보류 및 동결 시드**: `ag-1acbffce20092ea8` (`H-P18-E0-DIAGNOSTIC-QUESTION-CAUSAL-REUSE-V1`) `SCIENTIFIC_HOLD`, `official_e0_hold_preserved=true`. 동결 확인 시드 5개(`SEED_REGISTRY.json`, `freeze_sha256=d0e715c986eb...`) 일절 미사용.
- **작업 전후 무변경 확인**: `wdg_multicore/evidence/PROTECTED_ASSETS_INVARIANCE.json` 기준 11개 불변 원장·시드·Drive ZIP(`ProtoMind-WDG-01a-374dfab.zip`, `ProtoMind-WDG-01b-17dedf5.zip`) 바이트 SHA-256 100% 일치, `wdg01a/`·`wdg01b/` Git diff 0줄. (`PROGRAM_STATUS.json`은 호스트 예약 감시 프로세스가 `updated_at` 타임스탬프만 갱신했고 모든 의미 필드는 완전 불변 확인.)

---

## 3. 공통 어댑터 계약 (`wdg_multicore/contract.py`, `isolation.py`)

`wdg01b/protocol.py`를 출발점으로 이질적 Core(P18 H004, Track B v0.10.10)에 맞춘 다중 Core 평가 계약을 구현했다.
- **4대 영역(`CapabilityMatrix`)**: A(초기화·관측), B(질문·가설·예측), C(지식·기억·수정), D(평가·출처). 모든 기능은 `NATIVE_SUPPORTED`, `ADAPTER_EXPOSED`, `NOT_IMPLEMENTED`, `INCOMPATIBLE`, `UNVERIFIED` 중 하나로 명시한다.
- **평가 2수준 분리**:
  - `LEVEL_1_NATIVE`: 각 Core의 적격 환경·센서·행동 체계에서 영수증·출처·비용만 공통화.
  - `LEVEL_2_SHARED_WORLD`: 7개 의미 보존 불변식(`EnvironmentTransformContract`)을 모두 통과할 때만 허용, 위반 시 `INCOMPATIBLE` 및 fail-closed 예외.
- **19개 필수 출처 계약(`ProvenanceRecord`)**: `core_track`부터 `resource_receipt`까지 19개 항목 전부 검증(`validate_provenance_record`), 외부 기여의 `PROTOMIND_CORE_GENERATED` 오표기 차단.
- **독립 평가 및 예측 봉인(`SealedEvaluationRegistry`)**: `wdg01a`의 해시체인 SQLite(`no_updates`/`no_deletes` 트리거) + HMAC-SHA256 서명 영수증 + 중복 실행 차단 + 잠금 시각 선행 검증(`fixed_at <= evaluated_at`).

---

## 4. P18 H004 어댑터 구현·검증 결과 (`wdg_multicore/p18_adapter.py`)

- 원본 `p18_open_concept_h004/learner.py` (`Learner`, `Inquiry`, `choose`, `goal_plan`) 및 `p18_open_concept_h002/core.py` (`SharedRepresentation`, `IndependentPredictor`)를 수정 없이 노출.
- **Test A (원본 기능 보존)**: 동일 시드·관측·메뉴에서 직접 실행 vs 어댑터 실행의 선택 질문, VOI 점수 행렬, `shared`/`independent` 예측 배열, 2단계 목표 계획 **비트 단위 완전 일치**.
- **Level 1 Native 독립 프로세스 실행(개발 시드 `770101` Family C native)**:
  - Primary(`learner_pid=26540`, `evaluator_pid=17760`) vs Replay(`learner_pid=11284`, `evaluator_pid=13680`): `isolated=True`, `knowledge_revision=9`, `knowledge_state_sha256=c13099fb0434...` **완전 일치**, 홀드아웃 MSE(`independent=0.066838`, `shared=0.085972`) 및 목표 성공률(`0.8125`) 완전 일치. 예측 잠금 SHA는 시각 결합으로 실행별 고유(`e607cdc037f1...` vs `fed3ca53f300...`).
  - `rotated_swapped`(시드 `770301`) 및 `RANDOM`(시드 `770101`) 대조도 분리 프로세스·봉인·HMAC 영수증 통과.

---

## 5. Track B v0.10.10 어댑터 구현·검증 결과 (`wdg_multicore/track_b_adapter.py`)

- 원본 `track_b_v101/learner.py` (`Learner.observe`, `predict`, `rollout_sequences`, `snapshot`, `budget`), `track_b_v101/planner.py` (`planner.choose`), 및 v0.10.10 확장(`NoAuxSGDLearner`, `FlexibleDynamicsLearner`, `CrossAxisLearner`)을 수정 없이 노출.
- **Test A (원본 기능 보존)**: `v101_learner:growth`(BlindWorld) 및 `cross_axis_sparse`(CrossAxisDynamicsWorld E2) 모두 직접 실행 vs 어댑터의 `rollout_sequences`, `planner.choose`, `discovered`, `gamma`, `driver_axis`, `node_lut` **비트 단위 완전 일치**.
- **Level 1 Native 독립 프로세스 실행**:
  - `v101_learner:growth` (BlindWorld, 개발 시드 `880101`, 24에피소드): Primary(`pids=24260/1404`) vs Replay(`pids=11856/15052`) **완전 일치**, 진짜 관계 슬롯 `[7]` 승인 추적(`true_active_slots=[7,10,12,13,18,24,26]`), `holdout_mse=0.013936`, `propose_question=NOT_IMPLEMENTED`.
  - `cross_axis_sparse` (E2 개발 시드 `880201`, 24에피소드): `holdout_mse=0.002269`, `stored_slots=[10]`.
  - `cross_axis_sparse` (E2 Null 개발 시드 `880202`, 20에피소드): 관계가 없는 Null 환경에서 거짓 슬롯 `[19]` 승인이 관측됨(`true_slots=[]`) — 저장 슬롯 수를 자율 개념 발견 수로 집계해서는 안 되는 실증 증거.

---

## 6. 지원·미지원 기능 목록 요약 (`wdg_multicore/evidence/CAPABILITY_MATRIX.json`)

| 영역 / 기능 | P18 H004 (`VOI_COMBINED`) | Track B v0.10.10 (`Learner` / `CrossAxisLearner`) |
| --- | --- | --- |
| 초기화 / 관측 / 경험 갱신 | `NATIVE_SUPPORTED` / `ADAPTER_EXPOSED` | `NATIVE_SUPPORTED` |
| 행동·개입 선택 | `NATIVE_SUPPORTED` (`choose` 메뉴 선택) | `NATIVE_SUPPORTED` (`planner.choose` 목표 계획) |
| Core 자체 질문 생성 (`propose_question`) | `NATIVE_SUPPORTED` (단, 외부 제공 메뉴 한정) | **`NOT_IMPLEMENTED`** |
| 열린 문제·질문 생성 (`open_ended_question_generation`) | **`NOT_IMPLEMENTED`** | **`NOT_IMPLEMENTED`** |
| 경쟁 예측/설명 후보 (`propose_competing_hypotheses`) | `NATIVE_SUPPORTED` (2개 경쟁 신경망) | `ADAPTER_EXPOSED` (`events` 후보 슬롯 + 절제 대조) |
| 사전 예측 (`predict_before_observation`) | `NATIVE_SUPPORTED` | `NATIVE_SUPPORTED` |
| 지식 상태 식별·revision 계보 | `ADAPTER_EXPOSED` | `ADAPTER_EXPOSED` + `NATIVE_SUPPORTED`(`snapshot`, `events`) |
| 원본 Core 자체 체크포인트 복원 (`native_checkpoint_restore`) | **`NOT_IMPLEMENTED`** | **`NOT_IMPLEMENTED`** (`snapshot()`만 존재, `restore()` 부재) |
| 어댑터 전체 상태 체크포인트 저장·복원 | `ADAPTER_EXPOSED` (외부 구성요소) | `ADAPTER_EXPOSED` (외부 구성요소) |
| WDG-01a / 상호 공유 세계 (`LEVEL_2_SHARED_WORLD`) | **`INCOMPATIBLE`** | **`INCOMPATIBLE`** |

---

## 7. 출처 분리·질문·예측·지식 Revision·체크포인트·격리·비용 검증 요약

- **출처 분리 (Test C)**: P18의 모델 기반 선택만 `PROTOMIND_CORE_GENERATED`, 점수 공식·아키텍처·`RANDOM` 선택은 `HUMAN_SPECIFIED_PRIOR`, 후보 메뉴와 세계 법칙은 `EVALUATOR_ONLY`, 외부 실험 요청은 `EXTERNAL_RESEARCH_AGENT`. Track B `propose_question()`은 `NOT_IMPLEMENTED`를 반환하며 `strict=True`나 `PROTOMIND_CORE_GENERATED` 강제 표기, `planner.choose()`의 질문 재분류는 모두 예외로 거부한다.
- **체크포인트 및 재실행 (Test E)**:
  - P18 `weights_only` 복원: 즉시 예측은 일치하나 Adam 모멘트·이력 부재로 후속 학습이 분기함을 확인. `adapter_full` 복원은 즉시 예측과 2단계 후속 질문·학습·최종 상태 SHA-256이 **비트 단위 완전 일치**.
  - Track B `native_snapshot_only` 복원: `fit`/`hold`/`ep_base`/`discovered`/`optimizer`/`rng`/`cross_matrix` 누락으로 후속 학습이 분기함을 확인. `adapter_full` 복원은 8에피소드(2회 `grow()`) 후속 학습·예측·계획·상태 SHA-256이 **비트 단위 완전 일치**.
  - 손상된 체크포인트 SHA-256은 `CheckpointIntegrityError`로 거부(Test H).
- **센서·행동 의미 보존 (Section 7 / Test H)**: `wdg01a ↔ P18 H004`, `wdg01a ↔ Track B v0.10.10`, `P18 H004 ↔ Track B v0.10.10`, 누출 변환 모두 `INCOMPATIBLE` 판정 및 실행 차단. 각 Core의 Level 1 Native 가역 변환(P18 직교 회전+행동 교환, Track B 축·행동 치환)만 `COMPATIBLE`.
- **정보 누출 및 예측 봉인 (Test D, F, H)**: AST 정적 감사 0건 위반; 분리 OS 프로세스(`python -IBu` + `sys.meta_path` 차단)에서 평가 전용 모듈(`world.py`, `worlds.py`, `v1010_world.py`, `wdg01a.generator` 등) 직접 import 시도 전부 `InformationLeakageError` 차단; 비밀 키 주입 차단; SQLite `UPDATE`/`DELETE` 트리거 차단; 변조된 HMAC 영수증·오세계 영수증·중복 평가 전부 거부.
- **실측 비용 및 계측 오버헤드 (Test G)**:
  - **P18 H004 (5메뉴+초기교정)**: 원본 Core CPU `0.203125s`(RSS `273.00 MiB`) vs 어댑터 Core CPU `0.218750s` + 계측 오버헤드 `0.046875s` (총 `0.265625s`, RSS `273.20 MiB`, 247파라미터, 260업데이트).
  - **Track B v0.10.10 (16에피소드+계획)**: 원본 Core CPU `0.421875s`(RSS `283.12 MiB`) vs 어댑터 Core CPU `0.437500s` + 계측 오버헤드 `0.046875s` (총 `0.500000s`, RSS `284.87 MiB`, 576파라미터+122,910 LUT 스칼라).

---

## 8. WDG-01c 진입을 위한 부족한 기능 (`WDG01C_NOT_EXECUTED`)

`wdg_multicore/evidence/WDG01C_READINESS_CONTRACT.json`에 WDG-01c 5군 비교 계약(재사용군, 재사용 차단군, 신규 초기화군, 비통합 기준선, 강한 일반 학습기 + 공통 원리 부재 시 거짓 통합 피해/정당 거부 동시 평가)을 초안화했으며, WDG-01c는 실행하지 않았다.

진입 전 핵심 부족 기능:
1. **원본 Core 자체 직렬화/복원 부재**: P18 H004·Track B v0.10.10 모두 원본 코드에 완전 상태 복원 API가 없음(현재는 어댑터 외부 직렬화로 검증).
2. **미경험 센서·행동 재매핑 정렬 메커니즘 부재**: Track B는 원시 행동쌍 인덱스(`5+5*prev+act`)와 축 인덱스(`k, d`)에 직접 결합되어 있고, P18 H004는 이질적 세계 간 표현 정렬·망각 방지(consolidation) 메커니즘이 없음.
3. **자생 질문 및 거짓 통합 거부 게이트 부재**: Track B는 `propose_question` 자체가 `NOT_IMPLEMENTED`, P18 H004는 외부 메뉴 의존(`open_ended_question_generation=NOT_IMPLEMENTED`) 및 H002 `ConceptLedger` 미연결.
4. **공유 세계 계약 불호환(`SHARED_WORLD_INCOMPATIBLE`)**: WDG-01c는 Core별 Level 1 Native 전이 스위트로 분리하거나, 사전등록된 신규 Level 2 가역 변환 세계군을 별도 설계해야 한다.
