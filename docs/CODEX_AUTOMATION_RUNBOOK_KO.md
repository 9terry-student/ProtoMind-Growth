# ProtoMind Codex 자동화 운영 및 복구

Windows 운영 작업 트리는 `C:/pm-ag-workspace/ProtoMind-Growth-worktree`, 공식 연구 루트는 `C:/pm-ag-workspace/research`다. 실행기는 `pm_autonomous.codex_orchestrator`, 상태와 슬롯 계약의 진입점은 `pm_autonomous.supervisor`다.

## 상태, 중지, 실행

```powershell
Set-Location 'C:/pm-ag-workspace/ProtoMind-Growth-worktree'
git status --short --branch
python -B -m pm_autonomous.supervisor --mode codex-slots --status
python -B -m pm_autonomous.supervisor --mode codex-slots --stop
```

`--status`는 파일을 변경하지 않고 과학적 보류와 원래 저장된 단계 상태를 함께 표시한다. `--stop`은 현재 작업의 정지 요청을 기록한다. 역할 호출은 중단될 수 있으며 완료 영수증을 확인할 수 없는 경우 재개 시 중복 실행을 차단한다. CPU 작업은 실행기와 체크포인트의 정지 경계를 따른다.

현재 Cycle 15는 `SCIENTIFIC_HOLD`다. 아래 명령은 실행 가능한 별도 연구의 원장과 현재 작업을 확인한 경우 사용한다. 새 CLI 호출 전에는 같은 ChatGPT 계정의 자동 충전 상태, 포함 한도와 잔액을 확인한다. 공급자 조회는 포함 한도와 구매 크레딧 사용 여부를 검사한다. 자동 충전 상태는 운영자가 계정 설정에서 확인한다.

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
