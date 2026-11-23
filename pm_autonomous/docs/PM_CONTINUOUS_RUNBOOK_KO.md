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


## 5. Kaggle CPU 실환경 검증 게이트

### 제출 전 확인

- 개발 브랜치의 독립된 임시 루트를 사용한다. 연구 상태, 워크스페이스, CPU 브로커 DB, 원장, ResearchMemory는 모두 해당 루트 안에 둔다. 운영 예약 작업과 자동 백업은 사용하지 않는다.
- 비공개 합성 작업을 Primary 1회, Replay 1회로 제한한다. 운영 데이터, 동결 시드, 자격 증명, 개인 파일을 패키지에 넣지 않는다.
- 신규 연속 연구 사이클의 기본 실행기는 Kaggle이다. 최초 단계에서 실행기를 `ORIGIN.json`에 고정한다. 기존 Kaggle 인증으로 `kernels list --mine`을 조회해 소유자를 확인한다. 공급자가 실행을 수락하는지 제출 응답과 버전 상태로 확인한다. 일반 Kaggle CPU 외 자원을 요청하지 않으며, GPU·TPU 할당량과 작업별 승인 환경 변수는 제출 조건으로 쓰지 않는다. 인증이 없으면 `WAIT_CREDENTIALS`로 대기한다.
- 메타데이터에서 비공개, Accelerator None, GPU/TPU 및 인터넷 비활성화, 외부 데이터 소스 없음, 신규 CPU Kernel 버전 1을 확인한다. Cloud Run은 별도의 무료 할당량·비용·승인 검증이 갖춰질 때까지 차단 상태로 둔다.

### 합성 실험과 종료

- `test_remote_cpu_receipts_recover_without_local_execution`의 고정 합성 fixture를 사용한다. 임시 루트에서 생성한 개발 시드로 시드마다 32개 관측을 생성하고 동일한 세계를 두 arm에 준다. 알려진 합성 차이와 작은 `trace.json`은 검증 경로를 확인하기 위한 자료다. 과학적 발견으로 기록하지 않는다.
- Primary와 Replay는 별도 작업이다. 두 작업의 계산 예산은 합산 60초 이내이고, CLI 세션 제한 요청은 작업당 180초이다. Linux 래퍼에서 소비한 CPU 시간과 자식 프로세스 최대 RSS를 실행 영수증에 보존한다. 검증 1회에 세션 2개, 설정 상한 합계 360초를 계획치로 잡는다. 큐 대기, 컨테이너 초기화, 실제 무료 사용량 차감은 별도로 관측한다.
- Primary와 Replay의 `WORKER` 영수증으로 입력·실험 소스·하니스·결과·산출물 해시를 대조한다. 각 `EXECUTION.json`과 `_input_observation.json`의 해시, 사용한 Python/NumPy/PyTorch 버전, CPU 스레드 수, 시드 순서, treatment/control, falsifier와 controls도 확인한다. 두 작업의 결과와 산출물이 일치한 경우에만 격리 사이클을 완료한다.
- 문제가 생기면 격리 루트의 `STOP_REQUEST.json`으로 새 제출을 정지한다. `SUBMIT_INTENT.json`이 있으면 해당 버전의 상태와 출력만 조회한다. 확인 가능한 결과는 로컬 체크포인트에서 재사용한다. 원격 식별자 불일치, 영수증 검증 실패 또는 제출 여부 불명 상태에서는 자동 재제출, 로컬 실험, 완료 기록을 모두 막는다. 이미 실행 중인 원격 작업의 취소는 별도 승인과 명시적 조치가 필요하다.

2026-11-22 격리 합성 검증의 결과, 공급자 설정 재조회, 환경·SHA-256 증거는 [Kaggle CPU 실환경 검증 증거](KAGGLE_CPU_LIVE_VERIFICATION_20261122.json)에 보존했다.

### 운영 인계

- 예약 작업과 원장 작성자가 자연 종료한 시점에 활성 사이클·CPU 리스·미확정 원격 작업을 조회한다. 작성자가 잠금을 잡고 있거나 활성 사이클이 남아 있으면 기존 실행을 유지한다. 코드 교체 전에는 오케스트레이터와 연속 연구의 두 잠금을 모두 확보하고 상태를 다시 확인한다.
- 이전 사이클은 기존 실행기 증거를 사용한다. 저장된 Kaggle 제출 의도나 실행기 영수증이 있으면 같은 원격 작업을 조회한다. 외부 실행 증거가 없는 이전 사이클은 로컬 계약으로 이어간다. 운영 오케스트레이터는 신규 사이클에서 로컬 설정이 들어오면 대기한다. 격리 회귀나 명시적 레거시 호출에서는 로컬 계약을 사용할 수 있다.


### 협조적 사이클 인계

- 인계 기능을 포함한 버전에서는 연속 연구 상태 폴더에 `HANDOFF_REQUEST.json`을 원자적으로 생성한다. 형식은 `{"schema":"pm_cpu_handoff_request_v1","request_id":"<32자리 소문자 hex>"}`이다. 실행 중인 사이클의 역할·Primary/Replay·기록은 정상 완료되며, 경계에 도달하면 새 역할의 제출을 보류한다. 아직 발송하지 않은 예약 사이클은 같은 커서로 보존한다.
- 같은 요청의 `HANDOFF_READY.json`에서 요청·원장 꼬리·커서·ResearchMemory 해시와 최근 완료 사이클을 대조한다. 이 영수증은 영속화 경계를 증명한다. 교체는 기존 PID가 종료됐고 두 잠금을 정상 취득할 수 있으며, 예약 작업이 기존 실행을 계속하고 있지 않을 때만 진행한다. 두 잠금을 취득한 상태에서 요청 ID와 해시를 다시 검증한다.
- 기존 버전이 이미 실행 중이고 인계 파일을 읽는 기능이 없다면 새 인계 파일은 그 실행기를 멈추지 못한다. 기존 실행기의 `STOP_REQUEST.json`은 역할과 실험 내부에서도 작동하므로 활성 작업이 있는 동안 사용하지 않는다. 자연 종료 후 기존 복구 계약으로 이어갈 수 있는 체크포인트와 역할·리스·원격 상태를 증명한 경우에만 코드 교체를 진행한다.
- 새 버전의 `CODEX_DRIVER_STATUS.json`에 저장된 체크아웃 SHA와 실제 모듈 경로·SHA-256을 검증한다. 인계를 끝내거나 취소할 때는 같은 요청을 해제한다. 직전 버전으로 복귀할 경우 기존 버전이 현재 실행기·원격 의도를 정확히 읽을 수 있는지 먼저 확인한다. 기존 5분 예약 작업의 `IgnoreNew` 정책을 사용한다.
