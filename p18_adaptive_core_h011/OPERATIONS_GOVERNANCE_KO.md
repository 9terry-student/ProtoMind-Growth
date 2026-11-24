# P18 H011 운영 및 거버넌스 리드백 (`OPERATIONS_GOVERNANCE_KO.md`)

- **연구 ID:** `H-P18-H011-ADAPTIVE-CONCEPT-CORE`
- **연구 방향:** H010 아키텍처 결정서 **방향 B (근본적 학습 구조 재설계)** 승인 개발 연구
- **실행 브랜치 / 작업 공간:** `research/ag-p18-h011-adaptive-concept-core` @ `C:\pm-ag-p18-h011`
- **기준 H010 원격·로컬 HEAD:** `fde24d80338ce6c8d9fb430e63dcc12c720391cc` (직전 영수증 커밋 `81ad6f42130fa2bfb57ba82bee130856729fce41`, 데이터 커밋 `facd15c3052b960122840b802224c9e0932aae46`)
- **과학적 상태:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`
- **독립 검증 상태:** `NOT_INDEPENDENTLY_VERIFIED`

---

## 1. Governance Readback (`governance_readback`)

```yaml
governance_readback:
  repo_root: C:/pm-ag-p18-h011
  branch: research/ag-p18-h011-adaptive-concept-core
  head: fde24d80338ce6c8d9fb430e63dcc12c720391cc
  charter: docs/RESEARCH_CONSTITUTION.md @ a7bdb81f1e0545e06e9e5dce5d4c30ec0beb28bd
  guidance: docs/governance/README.md @ WDG-GOV-2026-11-23-v1 (tree b7f4ad5d9062a63ac9529602483dc1b18cb7738e)
  role_file: docs/governance/tracks/P18_CORE_MANDATE.md
  masterplan: docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md
  research_state: DEVELOPMENT_ONLY / SCIENTIFIC_HOLD / NOT_INDEPENDENTLY_VERIFIED
  protected_assets:
    - H001-H010 original code, reports, and raw archives (untouched)
    - Official E0 cycle ag-1acbffce20092ea8 (SCIENTIFIC_HOLD, verified_memory_revision=null)
    - Continuous CPU cycle cc-4d8c5e2aeb3f (WAIT_RESOURCE, verified_memory_revision=194)
    - Official SQLite live state: leases RELEASED=320 (active=0), slots RESULT=79/FAILURE=10/INTENT=1, remote_intents INTENT_REGISTERED=3
    - Frozen confirmation seeds, prior dev seeds, quarantined seed 771105
    - AI-Edison and Track B parallel research workspaces (completely isolated)
  experiment_origin:
    HUMAN_SPECIFIED_PRIOR: PyTorch differentiable slot architecture, AdamW, heteroscedastic NLL, 3-member bootstrap ensemble, sparse L1/softmax routing, receding-horizon MPC planner
    EXTERNAL_RESEARCH_AGENT: Antigravity (H011 architecture design, world generator, evaluator, rival comparators, statistical analysis — same designer limitation explicitly disclosed)
    PROTOMIND_CORE_GENERATED: Learned continuous slot representations, sparse routing weights, spawned/revised slot versions, estimated functional dependencies, heteroscedastic/epistemic uncertainty estimates, active inquiry selections, closed-loop actions
    EVALUATOR_ONLY: Hidden generative laws, shift times, true dependency masks, hidden confounders, clairvoyant oracle and information-feasible upper bound
  next_scientific_falsifier: >
    In Phase 1 (48 fresh worlds across 6 regimes), do learnable continuous concept slots eliminate
    H010's fixed-RFF representation bottleneck and match strong neural baselines (MODULAR_SMALL /
    MODULAR_NEURAL / REPLAY_NEURAL) under matched experience and CPU ceiling; and in Phases 2-5,
    do module growth, learned-dependency selective revision, heteroscedastic+ensemble uncertainty,
    and shared prediction-transition representations yield genuine functional advantages over
    equal-capacity dense/modular baselines?
```

---

## 2. 보호 조건 및 단계별 중단 원칙

1. **기존 자산 무변경:** `p18_wdg01_h005/`, `p18_wdg01_h006/`, `p18_wdg02_h007/`, `p18_wdg02_h008/`, `p18_wdg02_h009/`, `p18_wdg02_h010/`, `docs/`, 공식 런타임·시드 원장은 일절 수정하지 않는다.
2. **단계별 진입 게이트:** Phase 1(기초 표현 학습 게이트)을 먼저 실행해 진입 기준을 객관 판정한 뒤 Phase 2 → 3 → 4 → 5로 순차 진입하며, 각 단계 종료 시 진행·중단 영수증을 기록한다.
3. **시드 비겹침 감사:** H011 전체 144개 시드(`971101..975308`)를 저장소 추적 파일(6,661개), 공식 시드 레지스트리 2종, H006–H010 아카이브 및 노출 시드 `771105`와 개별 대조하여 0개 중복을 실행 전 `evidence/SEED_AUDIT.json`에 봉인한다.
4. **미수행·한계 정직 보고:** 실행하지 않은 항목은 `NOT_TESTED`로 표기하며, 동일 연구자(Antigravity)가 학습기와 세계 생성기를 함께 구현한 한계를 명시하고 `NOT_INDEPENDENTLY_VERIFIED` 및 `SCIENTIFIC_HOLD`를 유지한다. 별도 승인 없이 H012 또는 공식 확증 실험으로 넘어가지 않는다.
