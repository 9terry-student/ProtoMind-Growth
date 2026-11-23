# A. 운영 감사와 B. 거버넌스

관측일 2026-11-23 KST. 읽기 전용으로 Windows 프로세스, WSL 상태, 작업 스케줄러, Git, 공식 SQLite 원장 및 Drive 증거를 확인했다. 스냅샷의 상세 시각·행 해시와 보호된 시드 자료의 비교는 `evidence/OPERATIONS.json`에 있다.

## A. 실제 운영 상태

| 검사 | 관측 결과 |
|---|---|
| 공식 루트 및 브랜치 | `C:/pm-ag-workspace/ProtoMind-Growth-worktree`, `research/antigravity-autonomous`, HEAD 및 실제 원격 ref `1d9465c28b70e0e84b224202130521eb5edaf9fd`. 현재 작업 트리는 clean, 추적 분기 ahead/behind 0/0. 다른 로컬 분기에 로컬 remote-tracking ref에서 도달하지 못하는 커밋 17개가 있어 해당 작업은 보존했다. ChatGPT 프로젝트 루트는 Git 저장소가 아니다. |
| 공식 연구 | Cycle `ag-1acbffce20092ea8`, 17회 완료 기록, ResearchMemory revision **23**, `SCIENTIFIC_HOLD` / `VALIDATE_PROPOSAL`. Director와 검증 체크포인트가 남아 있다. 이 조회에서 daemon running=false, 당시 PID 22652 부재를 확인했다. E0는 제공된 순위 재생만으로 질문 생성, 질문 채널 복제·개입, 규칙의 독립 검증 및 인과적 재사용을 측정할 수 없어 보류되어 있다. |
| 별도 CPU 경로 | Cycle `cc-4d8c5e2aeb3f`, revision **194**, `PROGRAM_WAIT_RESOURCE` / `WAIT_RESOURCE`. 사유는 time budget으로 종료된 remote worker의 검증 증거 부재. 기록된 PID 9884·1676 부재. Windows의 ProtoMind 관련 예약 작업 일부는 Ready, 기존 Continuous v1은 Disabled, WSL 배포판은 Stopped였다. 현재 호스트에서 연구 작업 실행을 입증하는 프로세스를 찾지 못했다. |
| 리스 및 슬롯 | broker에서 315개가 RELEASED, 관측 시점에 활성 리스 0. 슬롯 90개는 RESULT 79, FAILURE 10, INTENT 1이었다. INTENT 슬롯 `4642f3806b6a4a1582fe0aa6f85f64ef`의 실제 실행 결과와 broker의 별도 원격 의도 3건은 `NOT_VERIFIED`. broker의 문자 그대로의 `UNKNOWN_OUTCOME` 행 0개는 미확인 결과의 해소를 뜻하지 않는다. |
| GitHub·Drive 대조 | E0 메모리 revision 23은 live/Drive/GitHub SHA-256 일치. E0 HOLD는 live/GitHub 일치. CPU revision 194는 live/Drive `MEMORY_LATEST.json` 일치. 시드 원장은 live/Drive의 원시 바이트와 GitHub 스냅샷 바이트가 다르지만 캡처한 seed 배열 및 메서드, 동결 hash/commit, UTC 필드는 같다. Drive의 공식 시드 절차 감사 영수증 해시도 기록했다. |
| P18 보호 | H002 Git/Drive 코드·문서·receipt·manifest 9개가 일치한다. H002 Drive ZIP SHA-256 `be7f6bbd1c952cd57dd45c34c0694ab11e9ed3456e1b933d623084f6fc2c9a84`, manifest 119개 항목 검증. M1d 기준 HEAD `0f06f946e31b8f6e47101940cbaa10b6aa8c363c` 및 개발 영수증을 읽었다. M0 G10, M0.1 G8·G11, M1 계열, H001·H002 및 E0/Cycle 15의 상태는 승격 대상이 아니다. 확인 가능한 동결 메타데이터·공식 시드 원장 및 H002 시드 1–4와 개발 시드의 중복을 대조했다. |

작업은 기존 Git 디렉터리와 별도인 `p18_h003_isolated` 단일 브랜치 복제본에서 수행했다. 초기 clone은 HEAD를 먼저 읽기 위한 `--no-checkout`이었고, 이후 명시적으로 읽기 전용 선행 영역을 sparse checkout 한 시점에 clean을 확인했다. 새 파일 경로는 `p18_open_concept_h003/`이다. 보류된 공식 슬롯·체크포인트와 원장을 통해 H003을 실행하지 않았다.

## B. governance_readback

```yaml
governance_readback:
  repo_root: C:/Users/Home1/.codex/.chatgpt-projects/g-p-6ae86a5d2d188191bf4f9a9a72d249e8/p18_h003_isolated
  branch: research/ag-p18-h003-question-value
  branch_head_at_start: 718ccbdbcbf89ead4a29f5ce1bbdf714dceaefd8
  charter: docs/RESEARCH_CONSTITUTION.md
  charter_git_blob: a7bdb81f1e0545e06e9e5dce5d4c30ec0beb28bd
  track: P18 Core
  role_file: docs/governance/tracks/P18_CORE_MANDATE.md
  governance_version: WDG-GOV-2026-11-23-v1
  governance_present_on_h003_base: true
  research_state: isolated H003 DEVELOPMENT_ONLY; E0 SCIENTIFIC_HOLD; CPU WAIT_RESOURCE
  protected_assets: official HOLDs, frozen inputs, receipts, pending intent and remote outcome NOT_VERIFIED
  next_falsifiable_question: Does estimated value improve future error with paired worlds and equal action ceilings?
  core_vs_external_origin:
    experiment: EXTERNAL_RESEARCH_AGENT
    algorithm: HUMAN_SPECIFIED_PRIOR
    fitted_scores_and_concrete_choices: PROTOMIND_CORE_GENERATED
    world_law_and_holdout_truth: EVALUATOR_ONLY
```

읽은 저장소 문서는 `AGENTS.md`, `docs/RESEARCH_CONSTITUTION.md` P01–P18 전문, `docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md`, `docs/governance/README.md`, `00_OVERVIEW_KO.md`, `01_MISSION_AND_BOUNDARIES.md`, `02_RESEARCH_ROADMAP.md`, `03_EVIDENCE_AND_EVALUATION.md`, `04_EXECUTION_AND_SYNC.md`, `05_THEORY_UNIFICATION_AND_INTEGRATION.md`, `06_WDG_01_FIRST_EXPERIMENT.md`, `07_DECISION_REGISTER.md`, `tracks/AI_EDISON_MANDATE.md`, `tracks/P18_CORE_MANDATE.md`, `tracks/TRACK_B_MANDATE.md`다. 또한 H002 보고서·사전등록 초안·`question_policy.py`·`study_h002.py`·`core.py`·`evaluator.py`를 읽었다.

Draft PR #1은 OPEN 상태이고 HEAD `7cb8b607421d37b0f77b9090bd438cb9d707ad17`은 이미 H002 기준의 조상이며 해당 13개 문서는 H002 기준에서 PR과 일치했다. PR 자체는 별도 검토 중이다. 운영 브랜치에 대한 전송이나 재로드를 이 확인으로 추론하지 않는다.
