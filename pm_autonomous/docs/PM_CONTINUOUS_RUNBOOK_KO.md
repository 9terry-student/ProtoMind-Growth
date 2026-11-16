# ProtoMind Antigravity 연속 자율 연구 운영 매뉴얼 (Runbook)

본 문서는 Antigravity 원격 환경(`/goal`, 서브에이전트 슬롯 브릿지, Google Drive 및 GitHub 복구)에서 ProtoMind 연속 자율 연구를 무인 또는 세션 연속으로 운영하는 표준 절차다.

---

## 1. 핵심 실행 원칙 및 절대 금지 사항

1. **원본 무변경**: `/home/antigravity/9terry-student/ProtoMind-Growth` (`main`), `track_b_v101/`, ContraMamba 소스/Drive(`TaskQueue/continuous/`), Codex Windows 경로는 절대 수정하지 않는다.
2. **작업 트리**: 모든 개발 및 연구 실행은 `/home/antigravity/ProtoMind-Growth-worktree` (`research/antigravity-autonomous` 브랜치)와 `/home/antigravity/pm_ag_workspace`에서 수행한다.
3. **지원되지 않는 자동 호출 금지**: Antigravity는 쉘 명령으로 외부 LLM을 직접 호출하지 않는다. 대신 `AntigravitySubagentBackend`(`--mode subagent`)가 슬롯을 생성하고 `AwaitingAgentTurn`으로 안전하게 일시 정지하며, 오케스트레이터 에이전트가 `invoke_subagent`로 `pm-ag-*` 서브에이전트를 실행한 뒤 `--submit-slot`으로 응답을 커밋한다.
4. **세션 간 연속 실행 권장 명령**: 다중 사이클 자율 연구를 중단 없이 진행하려면 채팅에서 `/goal` 명령으로 본 Runbook 절차를 시작한다.

---

## 2. 환경 복구 (새 VM / 세션 초기화 이후)

영구 스토리지(`/home/antigravity/.gemini/jetski/pm_ag_recovery/LATEST_POINTER.json`)와 Drive 폴더(`AntigravityContinuous/`, `TaskQueue/antigravity/`)를 기준으로 복구한다.

```bash
# 1) 워크트리 및 연구 워크스페이스 상태 복원·검증
PYTHONPATH=/home/antigravity/ProtoMind-Growth-worktree \
  /home/antigravity/.venvs/pm/bin/python -m pm_autonomous.supervisor --restore

# 2) 현재 상태 및 대기 슬롯 확인
PYTHONPATH=/home/antigravity/ProtoMind-Growth-worktree \
  /home/antigravity/.venvs/pm/bin/python -m pm_autonomous.supervisor --status
```

- `--restore`는 `registry/events_snapshot.jsonl`에서 SQLite 해시 체인 원장(`events.sqlite`)을 재구축하고, 모든 `memory/revision-*.json`의 `confirmed_facts` 단조 접두사 무결성(`verify_lineage()`)을 검증한다.

---

## 3. Live AI 서브에이전트 1사이클 표준 루프 (`--mode subagent`)

오케스트레이터는 다음 4단계 슬롯 핸드셰이크를 반복한다 (각 단계마다 `STATUS.json`의 `pending_slot` 확인):

1. **슬롯 생성/재개**:
   ```bash
   PYTHONPATH=/home/antigravity/ProtoMind-Growth-worktree \
     /home/antigravity/.venvs/pm/bin/python -m pm_autonomous.supervisor --mode subagent --once
   ```
2. **역할별 서브에이전트 호출**:
   - `DIRECTOR` → `pm-ag-director` (`PROMPT.md`, `OUTPUT_SCHEMA.json`만 제공)
   - `EXECUTOR` (또는 `executor-repair`) → `pm-ag-executor` (`PROMPT.md`, `OUTPUT_SCHEMA.json`만 제공; 샌드박스 허용 import는 `json`, `hashlib`, `sys`, `math`, `collections`, `decimal`)
   - `REVIEWER` (또는 `reviewer-repair`) → `pm-ag-reviewer` (**절대 `EXECUTOR_RESULT.json`을 전달하지 않음**)
   - `CRITIC` → `pm-ag-critic` (`PROMPT.md`의 검증된 `verified_metrics` 및 `posthoc_evaluation` 엄격 해석)
3. **슬롯 응답 커밋 (`--submit-slot`)**:
   ```bash
   PYTHONPATH=/home/antigravity/ProtoMind-Growth-worktree \
     /home/antigravity/.venvs/pm/bin/python -m pm_autonomous.supervisor \
     --submit-slot <SLOT_DIR> <RESPONSE_JSON> --subagent-id <CONVERSATION_ID>
   ```
   - `REQUEST.json`은 커밋 전부터 읽기 전용(`0444`)이며, 중복 커밋(`SLOT_ALREADY_CONSUMED`) 및 변조는 즉시 차단된다.
4. **사이클 완료 및 동기화**:
   ```bash
   # Drive 동기화 (SHA-256 readback 검증 포함) + 복구 포인터 갱신
   PYTHONPATH=/home/antigravity/ProtoMind-Growth-worktree \
     /home/antigravity/.venvs/pm/bin/python -m pm_autonomous.drive_sync
   PYTHONPATH=/home/antigravity/ProtoMind-Growth-worktree \
     /home/antigravity/.venvs/pm/bin/python -m pm_autonomous.supervisor --save-pointer
   ```

---

## 4. `WAIT_AUTHORITY`, 안전 정지 및 병렬 충돌 방지

- **미승인 학습/신규 gradient 차단**: `training=true`, `new_gradient=true`, `oracle_to_model=true`, `gpu=true` 제안은 자동으로 `hypotheses/awaiting_authority/`에 보존되고 `WAIT_AUTHORITY_IDLE`로 안전 정지한다. 사용자가 명시적으로 권한을 승인하기 전까지 학습을 강행하지 않는다.
- **정상 정지**: `--stop` 플래그(`STOP_REQUEST.json`) 또는 `SIGTERM` 시 현재 체크포인트 단계에서 안전 정지하며 `--clear-stop`으로 재개한다.
- **다중 호스트 클레임 락**: 단일 호스트에서는 `LOCAL_SINGLE_HOST_ONLY`(`CLAIMS.json`), 원격 병렬 실행 시에는 `GhCliRefTransport`(`refs/heads/ag-claims/*` Compare-And-Swap)를 사용하여 Codex와 가설·브랜치·Kaggle 슬러그(`pm-ag-*`)가 충돌하지 않도록 한다.
- **테스트 검증 명령**:
  ```bash
  PYTHONPATH=/home/antigravity/ProtoMind-Growth-worktree \
    /home/antigravity/.venvs/pm/bin/python -m pytest /home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/tests -v

  # baseline 테스트는 반드시 baseline 디렉토리에서 실행
  PYTHONPATH=/home/antigravity/pm_workspace/baselines/v101-a5c9713 \
    /home/antigravity/.venvs/pm/bin/python -m pytest track_b_v101/tests/test_blind.py -q
  ```
