# WDG-01c2 독립 평가 계약과 후속 Core 검증

2026-11-24 KST · **DEVELOPMENT_ONLY · SCIENTIFIC_HOLD · WDG01C_NOT_READY · CORE_DISCOVERY_UNVERIFIED**

24개 신규 개발 후보를 전수 조사해 Track B의 관계 필수 세계 13개를 확보했다. P18 H006과 Track B Inquiry-005의 고정 native 인터페이스는 독립 실행에서 어댑터 일치와 상태 복원을 통과했다. 두 후보의 본 전이 비교와 공식 WDG-01c 확증은 `NOT_EXECUTED`다.

## 기존 증거와 운영

- `WDG01C1_EVIDENCE_PRESERVED`. 01c1 `99a74d9f7608d4595a6de5e2b9bf12f21bde56b4`의 매니페스트 23개 항목을 Git 객체와 로컬 파일 모두에서 확인했다. 01c1 사전등록 `6cedfb231989fe5d24260f74ad6421e2566c12de`, 01c0 `35206910260273c608d19a75418e1cfbf54a7217`, Multi-Core `3268440eff540445f9ad5ec513f3c38ffe2df70b`을 사용했다. H004 `6222d426…`와 v0.10.10 `e21fa5bb…`의 기존 결과와 `CORE_QUESTION_CAUSAL_VALUE_FALSIFIED`, `P18_TRANSFER_AND_RETENTION_FALSIFIED_DEV`를 보존했다. Track B 관계 이득은 01c1 단일 세계의 국소 증거 상태다. [기존 증거·거버넌스 해시](evidence/custody.json)
- 운영 감사 10:43–10:51 KST에서 운영 HEAD `1d9465c28b70e0e84b224202130521eb5edaf9fd`와 실행 모듈 해시가 동일했다. `cc-4d8c5e2aeb3f`는 `WAIT_RESOURCE / REMOTE_REPLAY_VERIFICATION`과 Replay `time_budget`을 유지했다. Kaggle 표면의 COMPLETE 표기에도 Replay 검증 영수증은 없었다. Continuous CPU 194와 공식 23, SQLite 무결성 ok 404행과 JSONL 검증 접두부 403행, CPU 활성 lease 없음, 역할 영수증, 원격 제출 의도, E0/Cycle 15, 동결 시드, UNKNOWN_OUTCOME, 예약 설정을 확인했다. 기존 예약 작업의 시각과 드라이버 PID가 정상 갱신됐다. 신규 Kaggle 제출과 기존 운영 변경은 0건이다. [운영 전후 영수증](evidence/operations.json)

## 계약과 물리 적격화

| 판정 | 검증 범위 |
|---|---|
| `CROSS_TRACK_HANDOFF_PREPARED` | 01c1의 기억 손상, 재매핑 피해, 슬롯 절제 효과를 두 트랙의 검증 조건으로 전달하는 읽기 전용 문서 |
| `QUALIFICATION_TERMINATION_FIXED` | 유형별 12회 독립 예산, 첫 적격/예산 소진/평가기 오류를 별도 기록. 마지막 회차, 불출현, 조기 완료, 검색 소진, 오류, 부족 HOLD 등 회귀 검증 |
| `RELATION_REQUIRED_WORLD_POOL_VERIFIED` | 고정 E2 생성기 계열의 24개 개발 root 전수 조사·Replay 일치. 적격 13개, 부적격 11개, 오류 0개. |
| `RETENTION_EVALUATION_CONTRACT_READY` | A 상태 및 B 행 집합이 같은 순서×Adam 2×2, 4개 비교군, 국소 encoder/head 복원 분리 및 A/B 공동 판정 코드 |
| `ALIGNMENT_EVALUATION_CONTRACT_READY` | 동일 물리 기록의 native/센서/행동/결합 순열을 생성하는 평가자 전용 코드, 감지·보류·대응 추정·재사용·목표/A 보존의 별도 지표 |
| `LOCAL_RELATION_CAUSAL_EFFECT_REPLICATED` | `NOT_EXECUTED`. 13개는 물리 적격 세계 수다. 각 root에서 학습·관계 단독 절제·목표 채점을 실행해야 판정할 수 있다. |

물리 사전등록 `fa4ac32b469de942b038b77d4f7af1e943a665d9`에서 후보 root 전체, 최대 24개, 목표 유형별 검색 한도 12회, horizon 4, 관계 분리 0.24, 성공 오차 0.12를 봉인했다. 동일 물리 상태에서 625개 행동열을 계산하고 old 관계 한 개를 제거했을 때의 물리 반사실을 검증했다. 전체 후보의 적격 수는 관계 필수 13, 기본 24, Null 24, 잘못된 관계 5, false context 7이다. 계보 단위는 같은 E2 생성기에서 추출된 root이며 공식 확증 시드는 0개다. 두 실행의 전체 후보·탈락 사유·물리 증인은 정확히 일치했다. 과학 레코드 SHA-256은 `ada6b7c30c702abe0155e9843cb162263ffe4868ed01233519494bda86e5ef32`이다. 물리 단계에서 학습기 실행은 0회이며 13/24는 생성기 내 적격 빈도다. 본 관계 Core 성공률은 적격 조건부와 전체 모두 `NOT_EXECUTED`다. 공개한 개발 root와 정답 증인은 미래 블라인드 확인 집합에서 제외한다. [사전등록](physics_plan.json) · [물리 Primary](evidence/physics_primary.json) · [물리 Replay](evidence/physics_replay.json)

계약의 기억 공동 기준은 A 증가 ≤0.025, B 신규 대비 MSE 개선 ≥0.005, B 목표 성공 비열등이다. regret·보류·실제 행동은 별도 지표다. 두 모델의 출처와 capability를 비교했고 01c1 개입은 외부 지정으로 기록했다. 회귀 7개와 계약 4개가 통과했다. 현재 정렬 공개 입력 도구는 전단사 순열을 지원한다. 연속 회전·비식별 별칭과 2×2 전체의 후속 모델 성능 실험은 별도다. [평가 계약](EVALUATION_CONTRACT_KO.md) · [트랙 인계](HANDOFF_KO.md) · [회귀 영수증](evidence/tests.txt)

## 후속 Core와 최소 독립 실행

H005→H006의 유한 센서 후보에서 연속 추정으로의 변화, H006의 행동 대응 추정과 채널 검증/보류, Inquiry-003/004/005의 도달·질문 선택·경쟁 설명·재검사 변화를 읽기 전용으로 감사했다. 최신 SHA는 P18 H006 `2662389eafcde5c5d650474c12d366875dfa49a9`, Track B Inquiry-005 `5af23b4a2e346ddb6e0078d263c7c58363023d61`이다. H007은 로컬의 미커밋 설계만 관측돼 `CANDIDATE_NOT_READY`다. Inquiry-005가 6축·5행동 E2에서 관계 슬롯을 학습하고 다단계 목표를 계획하는 연결 역시 `CANDIDATE_NOT_READY`다. H006은 Adam을 쓰지 않아 Adam 2×2의 해당 축은 `NOT_IMPLEMENTED`다. [후속 감사](SUCCESSORS_KO.md) · [고정 원천 파일 SHA-256](evidence/sources.json)

`SUCCESSOR_CORE_ADAPTER_VERIFIED`는 두 후보의 아래 native 연결 범위에 적용한다. 각 트랙에서 개발 fixture 1개를 실행했다. 사전등록은 `ec857817ac797ad770296e57735049230eb8343f`이며 Inquiry-005 첫 실행의 검증기 인자 오류는 별도 보존했다. `94be56e979a0f51cb4752a5ef0c8ab37fdc9919d`에서 평가기 바인딩과 prior 허용 목록을 강화하고 두 후보 각각의 최종 Primary와 Replay를 다시 실행했다.

| 후보 | 실제 행동 및 관측 | 봉인 묶음 | 완료 learner CPU Primary/Replay | learner 최대 RSS Primary/Replay |
|---|---|---:|---:|---:|
| P18 H006 | A9/B9 외부 지정, C8 native 질문 선택, 관측 26 | 26 | 1.308 / 1.314 s | 80,760 / 81,404 KiB |
| Track B Inquiry-005 | 설정 56 + 탐침 28, 워밍업 이후 네 단계가 구조화된 대비 경로로 실행 | 56 | 0.124 / 0.120 s | 23,760 / 23,664 KiB |

P18의 마지막 두 출력 채널은 `REJECTED_UNVERIFIED`였다. 이는 해당 fixture에서의 원본 보류 기록이다. Track B는 워밍업 뒤 첫 의도에서 경쟁 설명과 목표 조건을 출력했다. 한 번의 native 추적으로 E2 관계 필수 목표, 장기 회피, 정렬, 거짓 관계 거부 성능을 판정하지 않는다. 본 기전 평가, 목표 성공·regret, 강한 일반 기준선 비교는 `NOT_EXECUTED`다.

고정 원본 직접 호출과 어댑터 출력은 비교한 모든 단계에서 일치했다. 실제 관측 이력과 상태 해시, native 선택, 경쟁 예측, 봉인→실현 결과→후속 학습을 저장했다. 직접 참조 실행과 같은 RNG/질문 또는 intent가 전체 상태 복원 후 재현됐다. 방식은 `ADAPTER_FULL_STATE_RESTORE`이며 두 Core의 `NATIVE_CHECKPOINT_RESTORE`는 `NOT_IMPLEMENTED`다. 후보 연구 산출물 자체의 전체 독립 확증은 이전 Hold를 유지한다.

학습기를 bubblewrap의 독립 mount와 네트워크 격리에서 `python -IBu`로 실행했다. 평가기 파일·키·호스트 디렉터리 및 외부 경로를 마운트하지 않았다. 읽기 전용 접근, 실제 평가 모듈 import 실패, 금지 입력, 변조 봉인·영수증, 체크포인트 손상 거부를 확인했다. 프리셋은 실제 학습 설정의 허용 키만 전송한다. HMAC은 실행 중 검증하고 일회 키는 공개 ZIP에 넣지 않았다. 보존 자료에서 잠금·결과 바인딩과 해시 체인을 다시 검증했다. 상태 직렬화 해시, 시각, PID, 네임스페이스 및 CPU 계측은 실행별 기록이며 과학적 Replay 비교에는 관측·고정 예측·결과·상태 계보를 사용했다. [검증 집계](evidence/summary.json) · [보존 원시 검증 도구](verify_evidence.py)

물리 계산 자체 CPU는 Primary 2.775초, Replay 2.926초였다. 전체 프로세스 계측은 각각 4.17 및 4.34초(CPU user+sys), RSS 39,000 및 39,208 KiB였다. 두 native 실행의 호스트 CPU는 집계에 따로 기록했다. 로컬 CPU를 사용했으며 유료 컴퓨팅과 신규 Kaggle 제출은 없다. 별도 Codex 연구 역할 호출 0건, 대화 토큰 계측은 `UNVERIFIED`다.

## 재현 명령

repo 루트에서 Windows PowerShell의 순수 계약 테스트와 보존 자료 검증을 실행할 수 있다.

```text
python -B -m unittest wdg_c2.test_qualification wdg_c2.test_contracts -v
python -B -m wdg_c2.verify_evidence
```

물리 계산과 native 최소 실험은 Python 3.13/NumPy 고정 런타임을 쓴다. 후자는 WSL, bubblewrap, 고정 소스의 Git 객체 및 별도 SciPy 런타임이 필요하다. 기존 결과와 다른 빈 출력 경로를 지정한다.

```text
python -B -m wdg_c2.physics --plan wdg_c2/physics_plan.json --output /tmp/c2-physics-new.json
python -B -m wdg_c2.run_successor --track p18 --output /tmp/c2-p18-new.json
python -B -m wdg_c2.run_successor --track tb --output /tmp/c2-tb-new.json
```

환경 해시, 사전등록·소스·원시 및 실패 자료는 결과 커밋의 매니페스트에 포함한다. 원격 Git과 Drive API 보존 검증은 별도 영수증으로 전달한다.

## 본 실험 진입

후속 Core에서 동일 학습 계보의 A 보존과 B 실제 목표 이득, 동일한 관측·비용의 강한 일반 학습기 비교, 센서/행동 변화에서의 정렬 또는 안전한 보류, 관계 없는 세계의 피해 통제, 새 비공개 독립 root의 사전 봉인 검증이 필요하다. Track B는 E2 의미를 그대로 지원하는 후속 Core와 적격 root 두 개 이상에서 대응 슬롯 절제 효과가 필요하다. 이번 연결 시험과 물리 개발 패널은 `WDG01C_NOT_READY` 및 `CORE_DISCOVERY_UNVERIFIED`를 유지한다.
