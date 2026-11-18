# AI-Edison Cycle 15 인계 기록

2026-11-18 KST. 기존 ProtoMind-Growth 연구 ID `ProtoMind`, 에이전트 네임스페이스 `antigravity`, Cycle ID `ag-b08b25c1adb745ff`를 사용한다.

## 복구 기준점

- 정식 완료 14회, ResearchMemory Revision 20, Cycle 15 `EXECUTOR / AWAITING_AGENT_TURN`. 현재 슬롯은 `4642f3806b6a4a1582fe0aa6f85f64ef`다. 원본 디스패치에는 검증된 `INTENT`만 있다. Antigravity 작업 공간, 관련 세션 scratch, GitHub 스냅샷, Drive 아카이브에서 Executor 소스·응답·완료 실험을 찾지 못했다.
- 인계 시작 HEAD `ef8491ae8635c051ec06ab091ee7760501c18bc1`은 로컬과 GitHub에서 일치했다. Windows Supervisor는 종료 상태였고, heartbeat PID는 존재하지 않았다. 기존 controller 잠금을 획득했고 CPU 브로커에 활성 리스가 없었다. Antigravity 앱 프로세스는 열려 있었다.
- 로컬 SQLite 원장과 GitHub·Drive JSONL의 116개 이벤트 체인이 일치했다. 갱신 전 Drive SQLite는 동일 체인의 115개 이벤트까지 보존했고, 마지막 차이는 Cycle 15의 가설 지문 등록이었다. Cycle 14 V1의 무결성 기각과 V2의 `FALSIFIED_VERIFIED_BY_INDEPENDENT_REVIEWER`를 확인했다.
- ResearchMemory Revision 0–20은 계보 검사와 로컬·Drive의 파일별 해시 검사를 통과했다. Git 사본의 Revision 0–13에는 CRLF 정규화 차이가 있었다. Revision 20은 세 위치에서 바이트가 일치했다.
- 등록된 Dev seed 5개의 입력·등록부 일치와 기존 개발 시드 및 동결 확인 시드와의 교집합 0을 확인했다. 정식 시드 실행은 0회다.

| 확인 대상 | SHA-256 |
| --- | --- |
| ResearchMemory Revision 20 | `033211b54444823f2dfe0c4e3a8e74b13c0d0fcd673da7e060cb0e3c93172b04` |
| Cycle 15 `PROPOSAL.json` | `caba6a6a8b0feddb13a6cdf925f1a83a31c19db9afc0c0876e2f588a82d99421` |
| Cycle 15 `INPUT.json` | `767d77d764fd92698af79cd2e33a630177a121d56c98ecb05660df072971bef3` |
| Cycle 15 `EXECUTOR.json` 단계 체크포인트 | `8707cf8a19ea314665ba37b2a7c60f3dd70e04f5e7bd89f8a1093cb5a7e86cff` |
| 기존 Drive Cycle 15 묶음 및 검증한 32개 멤버 | `7acbb5a544dbe172ab6bffd40bdaf087e2202a7cd5a09949429708a52f6a2281` |
| 기준선 `evidence/v09/checkpoints/model0.pt` | `b2685ea70ce68d6e9021c4dbf82e82cf20063bb71afd09f616b8d32e0ff780a3` |

## 정식 실행 보류 근거

**Track 1, 미관측 R4.** `data_split`의 지원 데이터는 R1–R3에만 있다. `implementation_request.track1_env_and_core_spec`의 미관측 R4는 `c4*z* + c4_q*z*^2`이며, 두 계수와 R1–R3 사이의 관계나 Core에 제공할 과제 단서가 없다. 독립 세션에서도 같은 결론을 얻었다. 정확한 `z*`가 체크포인트에 있더라도 사전 관측이 같은 두 환경이 R4의 두 계수 부호를 반대로 가지면 동일한 예측을 내야 한다. 실제 시드를 사용하지 않은 합성 예시에서 한쪽을 정확히 예측하는 동일 체크포인트 읽기값의 R²는 두 환경에서 각각 1.0000과 −3.1834였다. 이는 판정 규칙의 식별 가능성 검사다. R4로 목표값 적합이나 모델 선택을 하면 기존의 미관측 추론과 다른 측정이 된다. Clause 3과 공동 성공 판정을 위해 Director가 관측 가능한 정보에 근거한 R4 예측 계약을 사전에 확정해야 한다.

**Track 2, 반례 기억 효과.** 등록 비교는 전체 수정 정책 대 슬라이딩 재적합, 선택적 재검증 대 동시출현 삭제의 효과를 측정할 수 있다. 은퇴군은 반례 추적과 의존성 재구성을 동시에 끄므로 반례 기억의 독립 효과는 직접 식별되지 않는다. 두 정책의 A/B R² 차이를 +0.25로 고정한 합성 예시에서도, 미관측 대조군의 값에 따라 기억의 독립 효과는 +0.25, 0, −0.10이 가능했다. 기억 자체를 검증하려면 동일한 탐지기·그래프·수정 정책에서 기억 접근만 바꾸는 비교를 Director가 별도로 사전등록해야 한다.

위 검사와 독립 프로토콜 검토에는 공식 Cycle 15 결과가 없다. `PROPOSAL.json`, `INPUT.json`, 기존 슬롯 및 과거 판정은 보존했다.

## 실행기 검증 및 재개 계약

기존 연구 실행기의 격리된 임시 디렉터리에서 v0.9 체크포인트 로드, CPU 한 스레드의 결정론적 Torch Adam 업데이트, `.pt` 저장·재로딩 후 텐서 일치를 확인했다. 별도의 임시 슬롯에서 진행 중 상태에 대한 제출 차단, 원본 Antigravity `INTENT` 유지, Codex 출처 기록, 같은 세션의 멱등 제출, 다른 세션의 재제출 차단을 검증했다.

정식 재개 시 현재 `STATUS.json`과 기존 원장 잠금을 확인하고, 실제로 생성된 역할 응답만 아래 인터페이스로 제출한다. 각 역할의 실제 세션 ID를 기록한다.

```powershell
python -B -m pm_autonomous.supervisor --mode codex-slots --status
python -B -m pm_autonomous.supervisor --mode codex-slots --submit-slot SLOT_DIR RESPONSE_JSON --subagent-id SESSION_ID
python -B -m pm_autonomous.supervisor --mode codex-slots --once
```

Codex 제출에는 기존 슬롯 원장과 Supervisor 잠금이 적용된다. 연구 프로세스에는 사전등록된 상한을 전달한다. Independent Reviewer는 별도 세션에서 Reviewer 슬롯의 허용 입력만 받아 별도 실행하고, Scientific Critic은 독립 검증을 거친 결과로 판정한다. 역할을 호출하는 오케스트레이터가 연결되기 전에는 Supervisor가 각 역할 슬롯에서 대기한다.
