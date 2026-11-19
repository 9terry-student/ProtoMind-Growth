# ProtoMind Codex 자동화 운영 및 복구

Windows 운영 작업 트리는 `C:/pm-ag-workspace/ProtoMind-Growth-worktree`, 공식 연구 루트는 `C:/pm-ag-workspace/research`다. 실행기는 `pm_autonomous.codex_orchestrator`, 상태와 슬롯 계약의 진입점은 `pm_autonomous.supervisor`다.

## Windows 상시 실행과 과학적 승계

`C:/pm-ag-workspace/ProtoMind-Growth-worktree`의 `pm_autonomous/register_codex_windows.ps1`이 `ProtoMind Codex Autonomous Research` 작업을 등록한다. 로그인과 5분 간격의 복구 트리거를 사용한다. 같은 Windows 사용자 세션에서 Codex 구독 인증, Git 자격 증명, Drive Desktop 마운트를 사용한다. 재부팅 뒤 사용자가 로그인하면 원래 원장을 재개한다. 상태는 `research/state/CODEX_DRIVER_STATUS.json`의 PID와 작업 스케줄러를 함께 확인한다. `STOP_REQUEST.json`은 예약 작업의 재실행에도 적용된다.

```powershell
Set-Location 'C:/pm-ag-workspace/ProtoMind-Growth-worktree'
Get-ScheduledTask -TaskName 'ProtoMind Codex Autonomous Research'
Get-Content 'C:/pm-ag-workspace/research/state/CODEX_DRIVER_STATUS.json'
python -B -m pm_autonomous.supervisor --mode codex-slots --stop
```

`--continuous`에서 사이클과 역할 호출의 기본 상한은 모두 해제되며 각 실험의 사전등록 예산은 적용된다. 새 호출 전에 구독 한도와 구매 크레딧 잔액을 검사한다. 공급자가 확인한 모든 소진 창의 초기화 시각 중 가장 늦은 시각을 지난 뒤 공급자를 다시 조회한다. 공급자가 명시적으로 한도 소진을 응답했고 결과가 없는 시도는 그 근거와 reset 영수증을 남기고 같은 슬롯에서 재개한다. 확인할 수 없는 호출이나 실험은 증거를 보존하고 보류한다.

`--successor-of`는 현재 보류와 독립 Director 사전등록, 기존 슬롯의 INTENT와 원장, 활성 승인권한을 검증한다. 별도 사이클에 승계 증거와 원장 이벤트를 기록하고 새 Director 진입점을 지정한다. V1은 계속 제출과 실행이 차단된다. V2의 합성 잠금과 설계 노트는 다음 Director가 읽는 증거다. V2 정식 실행을 위해 별도 프로토콜이 요구하는 잠금과 시드 봉인은 기존 규약에 따른다. 새 Director가 별도 가설을 개발 전용으로 사전등록할 때 기존 개발 시드와 동결 확인 시드를 제외한다.

```powershell
# 공식 최초 승계에 한 번 사용
python -B -m pm_autonomous.supervisor --mode codex-slots --successor-of ag-b08b25c1adb745ff
# 수동 실행과 예약 작업 중 하나로 실행
python -B -m pm_autonomous.codex_orchestrator --continuous
```

완료 이벤트가 있는 Director 응답이 필드 계약이나 작업 유형 검사에서 거부되면 원본과 거부 영수증을 보존한다. 기존 역할 원장이 구체적인 거부 사유가 포함된 새 교정 슬롯을 할당한다.

사이클을 마치면 다음 Director 호출 전에 SQLite·JSONL·ResearchMemory와 슬롯 영수증을 Drive와 Git 연구 브랜치에 백업한다. Drive SHA-256 읽기 확인과 Git 원격 HEAD 확인을 기록한다. 백업 중 일시적 장애가 나면 같은 경계를 재확인한다. `WAIT_BACKUP` 상태에서 현재 작업 트리와 Git/Drive 영수증을 대조할 수 있다. Drive Desktop 경로의 읽기 영수증은 마운트의 바이트를 검사한다.

## 상태, 중지, 실행

```powershell
Set-Location 'C:/pm-ag-workspace/ProtoMind-Growth-worktree'
git status --short --branch
python -B -m pm_autonomous.supervisor --mode codex-slots --status
python -B -m pm_autonomous.supervisor --mode codex-slots --stop
```

`--status`는 파일을 변경하지 않고 과학적 보류와 원래 저장된 단계 상태를 함께 표시한다. `--stop`은 현재 작업의 정지 요청을 기록한다. 역할 호출은 중단될 수 있으며 완료 영수증을 확인할 수 없는 경우 재개 시 중복 실행을 차단한다. CPU 작업은 실행기와 체크포인트의 정지 경계를 따른다.

Cycle 15 V1은 `SCIENTIFIC_HOLD` 상태로 보존한다. 아래 명령은 실행 가능한 별도 연구의 원장과 현재 작업을 확인한 경우 사용한다. 새 CLI 호출 전에는 같은 ChatGPT 계정의 자동 충전 상태, 포함 한도와 잔액을 확인한다. 공급자 조회는 포함 한도와 구매 크레딧 사용 여부를 검사한다. 자동 충전 상태는 운영자가 계정 설정에서 확인한다.

```powershell
python -B -m pm_autonomous.supervisor --mode codex-slots --clear-stop --status
python -B -m pm_autonomous.codex_orchestrator --max-cycles 1 --max-turns 8
```

공급자가 기계 판독 가능한 초기화 시각을 반환했을 때만 `--wait-for-quota-reset`으로 대기한다. 슬롯 시도 아래 `QUOTA_WAIT.json`이 초기화 이후까지 대기를 유지한다. `STOP_REQUEST.json`을 확인하며 대기 중 모델 호출과 공급자 재조회는 발생하지 않는다. 재시작 직후에는 원장을 다시 읽는다. 이전에 명시적 실패가 기록된 역할은 `--retry-confirmed-failure`를 지정해야 새 시도를 열 수 있다.

합성 원장은 공식 루트와 다른 상위 디렉터리에 생성한다. `--research-root`를 넘기고 `--no-auto-sync-drive --no-auto-git-backup`을 함께 사용한다. 최초 격리 초기화에는 별도 합성 입력과 허용 범위를 준비한 뒤 `supervisor --bootstrap`과 Codex 슬롯 모드의 `--once`를 사용한다.

## 중단 상태 확인

| 관측 | 처리 |
| --- | --- |
| `COMPLETION.json` 또는 유효한 종료 이벤트 | 같은 요청·INTENT·세션·응답 해시로 기존 슬롯을 확인하거나 캡슐을 복구한다. |
| 공급자의 명시적 실패, 응답 없음 | 원본 이벤트를 유지한다. 포함 한도와 비용 게이트가 통과할 때만 제한적 재시도를 허용한다. |
| `UNKNOWN_OUTCOME` | 역할 `DISPATCH.json`, `events.jsonl`, `OUTCOME_OBSERVATION.json` 또는 CPU `SUBPROCESS_INTENT.json`과 `EXECUTION.json`을 비교한다. 완료 영수증이 확인되기 전까지 작업을 보류한다. |
| `WAIT_RESOURCE` | 브로커의 CPU 관측과 리스를 확인한다. 자원이 돌아오면 같은 원장으로 재개하여 기존 슬롯과 영수증을 재사용한다. |
| `INTEGRITY_FAILURE`, `SCIENTIFIC_HOLD` | 해당 입력·정책·증거를 보존하고 후속 판정을 기다린다. |
| `GIT_PUSH_FAILED` 또는 `GIT_PUSH_UNKNOWN` | `git status`, 로컬 HEAD, `git ls-remote`로 원격 반영 여부를 확인한다. 동일 SHA이면 기존 결과를 인정하고 원격이 앞섰으면 게시를 보류한다. |
| Drive 요청 중단 | API 경로에서는 `state/drive-upload-journal`의 INTENT, 대상 폴더·파일 ID, 다운로드 SHA-256을 비교한다. 확인되지 않은 작업의 진행을 보류한다. Drive Desktop 경로는 마운트 읽기 확인과 Drive API 원격 읽기 확인을 따로 기록한다. |

## 백업과 검증 복구

공식 백업은 활성 호출이 없는 상태에서 실행한다. Git 원격과 브랜치를 먼저 확인하고 작업 트리 및 인덱스를 깨끗하게 준비한다. 아래 첫 명령은 Drive와 Git 게시를 수행한다.

```powershell
python -B -m pm_autonomous.supervisor --mode codex-slots --backup-now --stage-label MANUAL_BACKUP
git rev-parse HEAD
git ls-remote origin refs/heads/research/antigravity-autonomous
```

백업은 위치를 고정한 원격 파일과 SHA-256 읽기 영수증, 일관된 SQLite 사본, JSONL, ResearchMemory, 사이클 번들을 사용한다. API 호스트에서는 업로드 후 다운로드를 대조한다. Git에는 연구 스냅샷 하위만 자동 커밋한다. 모호하게 중단된 Git 준비 작업에서 생긴 변경은 별도로 보존하고 diff를 확인한다.

복구는 같은 프로젝트의 검증된 아카이브로 공식 루트와 별도의 경로에서 먼저 수행한다. Drive 파일 ID·부모 폴더·파일 SHA-256과 tar 멤버 매니페스트를 검증한 다음 필요한 상태·권한·메모리·사이클·슬롯 파일을 임시 대상에 준비한다. JSONL 경로와 예상 SHA-256을 아래 명령의 변수로 지정한다.

```powershell
python -B -m pm_autonomous.supervisor --research-root $RestoredRoot --restore --snapshot-jsonl $VerifiedLedgerJsonl --snapshot-sha256 $ExpectedSha256
python -B -m pm_autonomous.supervisor --research-root $RestoredRoot --status
```

`--restore`는 원장과 ResearchMemory 계보를 검증한다. 이미 존재하는 SQLite 원장이 요청한 체인과 다르면 그대로 중단한다. 연구 루트를 옮긴 경우 원본을 남긴 채 복구 사본의 상태 경로를 검증된 내부 사이클·슬롯 디렉터리로 정리하고, 모든 절대 경로 및 희소 아카이브의 누락을 점검한다. 기존 V1 보류가 Git 스냅샷에서도 적용되는지 확인한다. 완료 영수증, 보존된 체크포인트와 현재 단계의 일치 여부를 검토한 뒤 실행 가능 판정을 내린다.

## P18 개정 활성화 및 개발 계약의 범위

정본 검사에는 `python -B tools/sync_research_constitution.py --check`를 실행한다. 승인된 신규 사이클은 해시를 점검한 P18 원문과 버전을 Director의 GOAL 스냅샷에 결합한다. 기존 GOAL 스냅샷이나 열린 역할 요청은 해당 사이클의 버전보다 우선한다. 레거시 authority/RESEARCH_CONSTITUTION.md와 기존 승인 레지스트리의 출처 해시는 역사적 증거다.

partition v1은 로컬 CPU에서 후보 2~256개, 행동 2~8개, 결정론적 세계 두 개, 단일 탐침, threshold_mass/minimax/outcome_count, 재현 가능한 시드·버킷·동률과 엄격 승리 검정을 지원한다. 비균일 사전, 다단계 탐침, 미검증 매핑 및 임의 실행 코드는 WAIT_PROTOCOL에서 차단한다. 양 역할의 독립 결과, 원시 행 및 예산을 Supervisor가 대조한다. 사전등록 대안 승률은 연속 후보 ID의 승리 집합과 모든 행동 회전을 열거한 fixture 확률 이하여야 한다.

요약 조회는 python -B -m pm_autonomous.supervisor --mode codex-slots --status --inquiry-report를 사용한다. pm_inquiry_summary_v1에서 공식 완료 수와 메모리 리비전은 원장·계보로 읽으며, 외부 개발 검정 성공은 명시적 외부 출처·독립 VERIFIED_RESEARCH·승리 기준·예산 통과를 모두 요구한다. 공급된 후보 비교, Core 자체 생성 질문·가설·독립 지식, 재발견·환경 규칙·인간 미지의 발견, 반례 재검증 및 후속 질문 계보를 합산하지 않는다. 0은 입증 건수이며 null은 계측되지 않은 항목이다. 실패 상태 값은 이벤트 수이므로 동일 사건의 반복 이벤트가 포함될 수 있다. 새 사이클의 ResearchMemory는 기존 P18 평가 아래에 버전이 붙은 부가 기록을 포함한다.

시드 발급 전 대립 승률 검증이 C21과 같은 이유로 실패하면 --successor-of가 해당 원장 이벤트, VALIDATE_PROPOSAL 체크포인트, 거부 재현, 독립 Director 슬롯·종료 해시, 후속 역할·입력·발급·CPU 작업 부재를 검증한다. 별도 사이클에서 신규 Director가 사전등록한다. 그 응답의 영수증과 백업을 검증한 뒤 Supervisor가 후보를 처리한다. C21 원본은 보류 기록으로 유지한다.

## 실행 전 Reviewer 거부 처리

원본 요청·응답과 역할 완료 영수증이 사전등록, 코드 잠금, 체크포인트 및 원장에 결합되어야 한다. 새 파티션 검토 요청에는 후보 포함 여부, 버킷 집계, 행동 이동별 선택과 통제 충족, 엄격 승률 및 정확 검정의 표준화된 사실표를 넣는다. Reviewer는 원본을 독립적으로 심사하고, 사실 반박은 키·값·근거를 제출한다. 거부하면 Supervisor가 반박과 사실표의 대조를 별도 영수증에 기록한다.

| 분류 | 처리 |
| --- | --- |
| 계약·수학·통계 오류 | 최초 거부를 보존한다. 실질적으로 다른 사전등록은 별도 승인과 독립 검토를 거친다. |
| 정보 유입·독립성 위반 | 역할과 결과를 격리하고 실제 요청·입력·실행 기록을 감사한다. |
| 지원되지 않는 프로토콜 | 시드 발급을 보류한다. 별도 실행 경로에는 검증 가능한 지원 계약이 필요하다. |
| 객관적 사실 오독 | 반박 전부가 객관적으로 반증되고 증거가 온전하면, 확인한 보류 해시를 지정해 다른 사이클로 한 번 승계할 수 있다. |
| 증거 불충분 | 독립 증거나 검증 가능한 반박을 확보할 때까지 보류한다. |
| 원장·슬롯·입력 무결성 실패 | 원장·슬롯·입력을 원격 체크포인트와 대조할 때까지 정지한다. |
| 실행 결과 불명확 | 실행 의도와 완료 증거를 대조할 때까지 정지한다. |

보류 해시를 확인한 뒤 기존 실행기를 멈춘 상태에서 별도 승계를 기록한다. 이전 역할·입력·CPU 작업을 자세히 검증할 수 없거나 원장 머리가 거부 이벤트와 다르면 승계는 차단된다. 동일 사이클의 사전검토 재호출 허용 횟수는 0이다. 새 Director는 다른 실험을 다시 사전등록하고 E0 자기 문제 발견 선행 메커니즘의 우선순위를 연구 선택 기록에 남긴다. 새 Reviewer는 자기 사이클의 동결 사전등록과 사실표를 받는다. 새 독립 승인과 이후 독립 관측 검증이 각각 필요하다.

```powershell
python -B -m pm_autonomous.supervisor --inspect-prereg-rejection $HeldCycle
python -B -m pm_autonomous.supervisor --mode codex-slots --successor-of $HeldCycle --prereg-rejection-sha256 $VerifiedHoldDigest
```

예약 작업을 멈춘 상태에서 전환을 기록하고 Git 원격 및 Drive 서버에서 증거를 다시 읽는다. 포함 사용량과 자동 충전 설정을 확인한 후 실행기를 재개한다.
