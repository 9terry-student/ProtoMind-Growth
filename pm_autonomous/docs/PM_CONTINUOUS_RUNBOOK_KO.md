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
4. **단계/사이클 완료 및 자동 외부 백업 (Drive + GitHub SHA-256 검증)**:
   - `supervisor.py --once` / `--daemon` 실행 시 주요 단계 전이(`AWAITING_EXECUTOR`, `AWAITING_REVIEWER`, `AWAITING_CRITIC`) 및 사이클 완료(`CYCLE_<N>_COMPLETED`)마다 **자동으로** Google Drive(`AntigravityContinuous/`, `TaskQueue/antigravity/`) 업로드 + readback SHA-256(tarball 멤버별 SHA-256 포함) 검증, `research_snapshots/antigravity/` GitHub 커밋·푸시(`research/antigravity-autonomous`), 및 `LATEST_POINTER.json` 갱신이 실행된다.
   - `memory/MEMORY_PROVENANCE.json`은 VM 복구 중 재구성된 과거 개정(`revision-000000..000005`, `RECONSTRUCTED_HISTORICAL_DURING_VM_RECOVERY`)과 라이브 원본 개정(`revision-000006+`, `LIVE_VM_ORIGINAL`)을 명시적으로 구분한다.
   ```bash
   # 수동 전체 백업 + SHA-256 검증 + GitHub 푸시 + 복구 포인터 갱신
   PYTHONPATH=/home/antigravity/ProtoMind-Growth-worktree \
     /home/antigravity/.venvs/pm/bin/python -m pm_autonomous.supervisor --backup-now --stage-label MANUAL_SYNC
   ```

---

## 4. 지속적 자율 연구 권한(`PM-USER-20261116-CONTINUOUS-AUTONOMOUS`), Gradient 계약 및 안전 정지

- **이원 권한 체계 (Authority Registry v2)**:
  - `PM-USER-20261116-CONTINUOUS-AUTONOMOUS`: 연구 헌장 P01~P17 범위 내에서 새 이론·아키텍처·학습 알고리즘·목적함수·gradient 경로·CPU 및 무료 GPU 학습·능동 경험 수집·인과적 Ablation·독립 검증·후속 연구를 사용자 개별 승인 없이 지속 수행(`normal_max_cycles=null`, `max_versions=null`, `fixed_final_architecture=null`). 기존 `WAIT_AUTHORITY` 후보는 `--upgrade-authority` 및 `--readjudicate`로 재심사·재개한다.
  - `PM-USER-20261116-DIAGNOSTIC`: 동결 기준선(`a5c9713`) 대상 읽기 전용 CPU 진단 권한을 별도 보존한다(`DIAGNOSTIC` 권한 하에서 `training=true`는 여전히 차단).
- **후보별 Gradient Ownership 계약 및 독립 검증**:
  - `gradient_ownership`은 고정 불변 구조가 아니라 각 연구 제안의 `gradient_ownership_contract`(`trainable_modules`, `frozen_modules` 상호 배타, `forbidden_gradient_paths`, `update_rule`, `verification_method`)로 사전 명세하고, `research_runner.py` 및 독립 Reviewer(P6)가 모듈별 `pre_sha256`/`post_sha256`/`max_abs_delta`와 `oracle_to_model == False`를 실측 검증한다.
- **절대 차단 불변식 (`WAIT_AUTHORITY` / `FORBIDDEN_OPERATION`)**:
  - 정답 유출(`oracle_to_model=true`, `oracle_to_policy=true`), 동결 확인 시드(`FROZEN_V101_CONFIRMATION_SEEDS`) 개발 재사용, 기준선 `a5c9713` 또는 과거 사이클 소급 수정, 유료 과금·계정 전환·API 키 fallback·할당량 우회, ContraMamba/Codex 침범은 무조건 차단된다.
  - 모든 신규 학습·평가는 `blind_env.py`의 `BlindEnvSession`(생성된 `>=10^12` 분리 `dev_seeds` 및 `episode_seed_offset` 동일-월드 홀드아웃 지원, 비공개 `_spec` 캡슐화)과 학습 종료 후 사후 `evaluate_blind_learner()`로만 수행한다.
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
