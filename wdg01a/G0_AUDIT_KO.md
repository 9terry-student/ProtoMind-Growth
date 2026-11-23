# World Discovery G0 감사

**판정** `AUDITED_WITH_HOLDS`. WDG-01a 격리 개발 A–G 통과. 운영 병합, 독립 확증과 Core 독립 발견 판정은 보류다.

## 운영 기준선과 거버넌스

| 기준 | 확인된 GitHub HEAD |
| --- | --- |
| `research/antigravity-autonomous` | `1d9465c28b70e0e84b224202130521eb5edaf9fd` |
| `docs/world-discovery-edison-20261123-165426-9204` | `e3f5a343e3094d352813a989f04763efe2a940d6` |
| `research/p18-open-concept-h002-active-questions-20261123` | `718ccbdbcbf89ead4a29f5ce1bbdf714dceaefd8` |
| `research/ag-blind-compositional-v1010` | `e21fa5bb02816df5dd2ea6eb4d9927078783ddac` |

문서 커밋에는 운영 HEAD를 부모로 하는 Markdown 추가 13개가 있다. 기존 소스·정책 파일·원장 변경은 0건이다. 운영용 체크아웃은 `C:/pm-ag-workspace/ProtoMind-Growth-worktree`이며 미커밋 변경 0, upstream 대비 앞섬·뒤처짐 각각 0이다. 운영 커서가 Replay에서 보류 중이고 5분 예약 실행이 유지되고 있어 지속적으로 보장된 인계 경계를 확보하지 않았다. 문서 커밋은 로컬 격리 브랜치 `development/wdg-01a-independent-evaluator`의 기준으로 적용했다. [운영 스냅샷과 문서 SHA-256](evidence/operations.json)

**governance_readback** · AI-Edison · `WDG-GOV-2026-11-23-v1` · 문서 기준 `e3f5a343`. `AGENTS.md`, P01~P18 헌장 전문, 마스터플랜, `docs/governance/` 12개 전체와 세 역할 문서, Windows Codex 운영과 Continuous CPU 매뉴얼·사이클 기록을 대조했다. 헌장과 마스터플랜의 Git 바이트 SHA-256은 `2552c63c30867a5ed0f13536072856b6019205f78c318618a581e76a9472a1ed`로 일치한다. 보호 대상은 공식 E0, Cycle 15 V1과 기존 슬롯, 확인 시드, 현재 원격 Replay 및 격리된 미확정 결과다. 신규 WDG 가설은 외부 에이전트 출처다. 다음 반증점은 수동 이력이 같은 두 설명이 미경험 개입에서 갈라지는지다. [전체 경로와 파일 해시](evidence/operations.json) · [격리 개발 계약과 반증 결과](README_KO.md)

## 읽기 전용 운영 감사

- Continuous CPU는 `WAIT_RESOURCE`, 현재 커서는 `cc-4d8c5e2aeb3f`의 원격 Replay 검증 단계다. 마지막 실행기 체크아웃은 `1d9465c2`다. 드라이버 영수증의 `codex_orchestrator.py` SHA-256 `238a98aab76f03fdd48a8551005c65b7a6e160d16f799df0cf3d55fa3dcc51d1`과 `continuous_research.py` SHA-256 `cc4e29842ccf0d91fbb8a8ef97cbf0b6d8c2268338cf891b0dc6ace888db1ed0`은 운영 파일과 일치했다.
- 현재 사이클 Director·Director 교정·Executor는 완료 영수증이 있다. Critic dispatch는 없고 캡처 시점에 활성 연구 프로세스 및 CPU 리스는 관측되지 않았다. CPU 리스 315개는 `RELEASED`다. 예약 작업은 운영 5분·상태 조회 15분 `Ready`, 이전 v1 작업 `Disabled`다. 활성 quota 대기 영수증은 관측되지 않았고 계정 잔여량은 `UNVERIFIED`다.
- ResearchMemory는 Continuous CPU rev 194와 공식 레거시 rev 23이다. SQLite 무결성·이벤트 해시 체인은 각각 통과했다. Continuous CPU JSONL 403행은 SQLite 404행의 검증된 접두부이며 최신 제안 이벤트 1행의 내보내기가 뒤처져 있다. 레거시 SQLite·JSONL은 152행이 완전히 일치했다. 차이 때문에 복구·재작성 작업을 실행하지 않았다.
- Kaggle 버전 1의 Primary 두 건과 Replay 한 건은 제출 의도 및 접수 증거가 있다. 공급자 상태 문자열은 세 건 모두 `COMPLETE`다. 첫 Primary의 과학 영수증은 실패했고 두 번째 Primary 결과만 수집됐다. Replay의 수집 결과는 `REMOTE_WORKER_DID_NOT_VERIFY`, 진단은 `time_budget` / `TimeoutError`다. 검증된 Replay 결과와 사이클 검증 영수증은 없다. 별도 기술 보류로 기록한다.
- `cc-ff7c685ee376`은 `UNKNOWN_OUTCOME`으로 격리됐다. 격리 아카이브와 Continuous CPU rev 194 발행 ZIP의 SHA-256을 Drive Desktop 바이트와 GitHub 원격 blob에서 대조했다. 현 보류 Replay는 rev 194 완료 백업에 포함되지 않는다. Drive API 서버 직접 읽기와 계정 잔여량은 이 감사의 미확인 항목이다.
- 공식 E0 `ag-1acbffce20092ea8`와 Cycle 15 V1 `ag-b08b25c1adb745ff`의 `SCIENTIFIC_HOLD`, Cycle 15 원본 슬롯 INTENT 및 v0.10.1 동결 시드·freeze 문서의 해시를 보존했다. 레거시 백업 라벨에 쓰인 `CYCLE_15_ag-c475b793092854c5_COMPLETED`는 별도 원장 ID의 완료 영수증이다. 이번 작업의 기존 원격 재제출, 운영 커서·ResearchMemory 수정, 보호 시드 사용은 각각 0건이다.

[원장·원격·역할·리스·보호 자산 상세](evidence/operations.json)

## 출처 감사

집계 단위는 각 레인에서 중복 제거한 **사이클 ID**다. 제출·실행 시작은 실제 dispatch/시작 또는 실행 증거가 있는 사이클 수다. 기술 실패 사이클과 제출·실행 시작 집합은 겹칠 수 있다. 보류는 `WAIT_RESOURCE`, `WAIT_AUTHORITY`, `WAIT_PROTOCOL`, `SCIENTIFIC_HOLD`, `UNKNOWN_OUTCOME`이다. 해시가 결합된 두 worker의 Core 인과 trace가 일치할 때에만 검증된 Core 추적으로 센다.

| 레인과 출처 | 제출·실행 시작 | 완료 | 기술 실패 | 보류 | 검증된 Core 추적 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous CPU · `EXTERNAL_METHOD_STUDY` | 197 | 191 | 9 | 2 | 0 |
| Continuous CPU · `DIRECT_CORE_INTERVENTION` | 3 | 3 | 0 | 0 | 3 |
| Continuous CPU · `CORE_SELF_DISCOVERY` | 0 | 0 | 0 | 0 | 0 |
| 레거시 공식 · `EXTERNAL_METHOD_STUDY` | 13 | 14 | 0 | 0 | 0 |
| 레거시 공식 · `DIRECT_CORE_INTERVENTION` | 0 입증 | 0 입증 | 0 입증 | 0 입증 | 0 입증 |
| 레거시 공식 · `CORE_SELF_DISCOVERY` | 0 입증 | 0 입증 | 0 입증 | 0 입증 | 0 입증 |
| 레거시 공식 · 출처 `UNVERIFIED` | 3 | 3 | 4 | 12 | 미확인 |

레거시 집계에서 완료와 제출 증거의 보존 범위는 다르다. 레거시의 `FAILURE_REVISION` 81개는 같은 사이클의 반복 상태를 포함한다. Continuous CPU의 `SUPPORTED` 126, `FALSIFIED` 29, `PARTIALLY_SUPPORTED` 1, `INCONCLUSIVE` 38은 합성 실험 판정이다. 고정 InquiryCore의 개입 3건은 모두 반증됐다. 일부 MSE 감소 또는 질문 채널 제거에 따른 행동 변화는 그 실행에서 관측된 메커니즘 증거다. Core 자율 발견을 충족하는 출처·질문·경쟁 이론의 실행 계보는 관측되지 않았다. 외부 Codex Director의 가설은 `EXTERNAL_RESEARCH_AGENT`로 기록했다. [사이클별 출처와 영수증](evidence/operations.json)

## 병렬 연구 맥락과 보호

P18 H002 영수증은 36 개발 에피소드·공식 확증 0·`SCIENTIFIC_HOLD`다. 경쟁 모델의 불일치를 사용한 능동 선택은 관측 벡터 후보가 주어진 개발 조건이며, M1d 연결과 세계 간 재사용은 미검증이다. Track B v0.10.10은 기본 동역학과 거짓 관계 절제의 개발 증거가 있으며 확인 표본·예산 계약이 보류됐다. 두 소스 트리는 읽기 전용 맥락으로 활용했다. P18 Draft PR #1은 열려 있다. [P18 H002 영수증](https://github.com/9terry-student/ProtoMind-Growth/blob/718ccbdbcbf89ead4a29f5ce1bbdf714dceaefd8/p18_open_concept_h002/RECEIPT.json) · [Track B 개발 보고서](https://github.com/9terry-student/ProtoMind-Growth/blob/e21fa5bb02816df5dd2ea6eb4d9927078783ddac/docs/TRACK_B_V0_10_10_REPORT_KO.md) · [P18 Draft PR](https://github.com/9terry-student/ProtoMind-Growth/pull/1)
