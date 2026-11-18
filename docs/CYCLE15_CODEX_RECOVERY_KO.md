# AI-Edison Cycle 15 복구 판정

## 원본과 후속 사전등록

Cycle 15 `ag-b08b25c1adb745ff`의 V1은 `EXECUTOR / AWAITING_AGENT_TURN`에서 과학적 보류 상태다. 완료 사이클은 14개이며 ResearchMemory는 Revision 20이다. 기존 슬롯 `4642f3806b6a4a1582fe0aa6f85f64ef`에는 원본 `INTENT`가 있다. Supervisor와 Codex 오케스트레이터는 원본 Cycle 15에 대한 실행과 제출을 `SCIENTIFIC_HOLD`로 차단한다.

독립 Director의 실제 Codex 세션 `01a1eeef-aa49-7263-855b-60eaf5d8e6d7`은 R1–R3와 모든 사전 이력이 같은 두 세계에서 R4의 계수만 달라질 수 있음을 확인했다. 원본 Clause 3의 R4 부분과 전체 공동 성공 판정은 보류한다. Phase 1 표현 합성·직교성·개입, R1–R3 전이, 통합·압축의 성능과 형식 감사, Track 2의 정책 묶음 성능, 예산 준수는 각각 시험할 수 있다. Director는 Clause 1의 순진 제거 대조군 판정 방향과 괄호 설명 사이의 충돌도 기록했다.

독립 Director가 작성한 [V2 설계 사전등록](../research_snapshots/antigravity/hypotheses/preregistrations/H-P18-C15-DIAGNOSTIC-V2.json)은 실행 전 계획으로 기록했다. 원본의 시드와 판정 조건은 보존했다. V2는 R4의 수치 지원을 독립 OOD 질의와 분리한다. 동결된 표현이 참 잠재량의 비퇴화 아핀 변환이고 지원 특징행렬에 완전열계수가 있으면 이차 읽기층이 식별된다. 학습한 표현의 붕괴와 OOD 오차는 해당 조건의 실험 결과에 반영한다.

Track 2 V2는 과거 반례 접근과 의존성 기반 표적 선택을 2×2로 교차한다. 모든 조건에 같은 관측 로그, 현재 오류 이벤트, 검출기, 갱신 연산과 계산 상한을 적용한다. 선택·무효화·재검증·수정이 바뀌는 경로를 기록하고, 별도 체크포인트 질의에서 A와 합성 B의 사후 예측 및 C의 보존을 재현한다. 효과는 고정 행동 로그와 공통 검출기에 조건부다. 원래의 은퇴 및 일괄 삭제 정책 비교는 정책 묶음의 기준선으로 활용할 수 있다.

V2에는 개발·확인·독립 재현별로 분리된 세계 집합과 실패·불확정 규칙을 사전등록했다. 실행 코드와 생성 분포, 계측 경계는 독립 검토 뒤 잠가야 한다. 원본 V1을 보존하는 후속 실험 이행과 이 잠금이 끝난 뒤 새 시드를 배정한다.

## Codex 슬롯 실행

```powershell
python -B -m pm_autonomous.supervisor --mode codex-slots --status
python -B -m pm_autonomous.codex_orchestrator --max-cycles 1 --max-turns 8
```

대기 슬롯이 유효하고 과학적 보류가 해제된 연구에 적용한다. 현재 공식 작업 공간에서 두 번째 명령은 과학적 보류를 반환한다. 기존 초기화된 별도 테스트 원장에는 `--research-root`를 넘긴다. 로컬 테스트에서 외부 동기화를 끄려면 `--no-auto-sync-drive --no-auto-git-backup`을 사용한다.

보류 결정이 담기기 전의 사이클 묶음을 복구한 경우에도 연구 브랜치에 기록된 보류를 적용한다. 로컬과 Git의 결정 내용이 다르면 무결성 오류로 중단한다.

- 새 호출 전 ChatGPT 포함 사용량과 구매 크레딧 잔고를 확인한다. 각 역할은 빈 작업 디렉터리에서 독립적인 읽기 전용 Codex 세션으로 호출된다. 슬롯 요청과 응답 스키마, CLI 이벤트, 세션 ID, 사용량과 해시를 같은 슬롯 아래에 보존한다.
- 검증된 응답은 기존 `--submit-slot` 계약으로 전달한다. 같은 슬롯을 다시 열면 저장된 완료 이벤트와 이미 제출한 응답 캡슐의 해시를 확인한다. 제출 원장 기록 뒤 파일 쓰기가 끊긴 경우 동일한 세션과 응답으로 캡슐을 복구한다.
- 한도 초과와 같이 확정된 실패는 포함 사용량이 가용해진 뒤 `--retry-confirmed-failure`로 재시도할 수 있다. 결과를 확인할 수 없는 호출은 보존하고 멈춘다. `supervisor --stop`으로 정지 표식을 저장하고, 운영자가 상태를 확인한 뒤 `supervisor --clear-stop`으로 재개할 수 있다.
- CPU 작업에 완료 영수증이 있으면 응답을 복구한다. 완료 여부가 불명확한 작업은 재실행 전에 멈춘다. 확인된 이전 시도의 시간은 해당 역할의 사전등록 예산에서 차감한다.
- Reviewer는 Executor의 수치 결과 없이 별도 코드를 작성하고 별도 작업 경로에서 실행한다. 일치 여부와 결과 해시는 Supervisor가 Critic에 전달한다. 연구 Python 경로 제약은 기존 정적 검사와 런타임 감사 훅을 바탕으로 하며, 네이티브 라이브러리까지 격리하는 OS 경계의 검증은 남아 있다.

## 확인 범위

- 로컬·GitHub·Drive의 원장 116개 이벤트와 완료 14개를 대조했다. ResearchMemory 리비전 0–20의 계보와 Drive 바이트 해시를 검증했다. 기존 Cycle 15 시드 5개는 등록부와 일치하며, 이전 개발과 동결 확인 시드 집합과 겹치지 않는다. 공식 시드 실행과 Executor 제출은 0회다.
- Drive 영수증 86개 항목과 사이클 묶음 16개의 모든 멤버를 확인했다. 현재 Cycle 15 원격 묶음의 SHA-256은 `4a8d62398f0f3caf6b51a274a7d105359d25d35854bec074dc0269b0d369e348`이며 32개 멤버의 해시가 매니페스트와 일치했다. [인계 문서](https://drive.google.com/file/d/1p6HZsFsUdpw_8u50av35G8SFf9_GW6nk/view)와 [복구 SHA-256 매니페스트](https://drive.google.com/file/d/19hXvCDuluM9YcWBAjdrO-UPQfSWeyGnV/view)도 원격 바이트에서 확인했다.
- 공식 연구와 격리된 합성 실행 `ag-1d6b05dbd3a14e67`에서 실제 Director, Executor, Reviewer, Critic 네 세션을 연결했다. Executor와 Reviewer의 정수 합산 결과 `41`이 바이트 단위로 일치했다. Critic이 재현 결과를 확인했고 합성 원장의 ResearchMemory가 Revision 1까지 진행했다. 별도 PyTorch 진단에서 지원 집합으로만 맞춘 읽기층을 저장하고 새 프로세스에서 체크포인트만으로 OOD 예측을 재현했다. 이 결과는 도구 연결과 평가 계약 검사에 해당한다.
