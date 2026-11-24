# Phase 0 — H007 코드·증거 추가 독립 감사 보고서 (H007_ADDITIONAL_AUDIT_KO)

- **감사 대상:** `p18_wdg02_h007/` @ `a069df9a56cafb90bb9384846bf35af66040b21d` (원본 H007 코드·결과 일절 미수정)
- **감사 목적:** H008 설계 전 H007의 방법론적 혼입, 초기 상태 비대칭, 정보 경계 누출, 보호 시드 노출 이력을 실제 코드 줄 번호와 원시 기록 기준으로 확정한다.

---

## 1. 구조 성장과 개정 능력의 혼입 (Section 3.1) — **CONFIRMED CONFOUND**

- **실제 코드 위치:** `p18_wdg02_h007/core.py:1171-1172`
  ```python
  if self.arm == "GROWTH_FULL":
      self._check_dependency_guided_revision(step)
  ```
- **진단:** H007에서 `GROWTH_BLOCK`, `H006_STATIC`, `FIXED_CAPACITY_MATCH`, `NONINTEGRATING`, `MIXTURE_OF_EXPERTS`, `PRETRAINED_NEURAL`, `REPLAY_NEURAL` 모두 시간적 법칙 변화 감지 및 사후 재학습(개정) 알고리즘을 **전혀 보유하지 않았다**.
- **과학적 함의:** H007 `W5_E`에서 `GROWTH_FULL`(`0.0913`)이 `GROWTH_BLOCK`(`0.2819`)과 `REPLAY_NEURAL`(`0.3029`)을 크게 앞선 결과는 **(a) 공유 중간 요인 구조 성장의 고유 효과**와 **(b) 변화 감지+선택적 재학습 알고리즘의 유무**가 혼입되어 있다.
- **H008 해결책:** Phase 1에서 `STATIC_NO_REVISION`, `STATIC_WITH_REVISION`, `GROWTH_NO_REVISION`, `GROWTH_WITH_REVISION` 2×2 요인 실험과 동일 개정 기능을 부여한 `FIXED_LOWRANK_WITH_REVISION`, `FIXED_CAPACITY_WITH_REVISION`, `REPLAY_NEURAL_WITH_REVISION`, `MOE_WITH_REVISION`을 동일 감지 신호·동일 예산으로 직접 대조하여 주효과와 상호작용을 분리한다.

---

## 2. 질문 절제군 초기 상태 및 경로 복구 방식 (Section 3.2) — **CONFIRMED FLAW**

- **실제 코드 위치:** `p18_wdg02_h007/study.py:395-399`
  ```python
  for qm in P["question_ablation_arms"]:
      q_model = copy.deepcopy(gc_full)
      ...
      effective_qm = "STRUCT_GUIDED_Q" if qm == "Q_PATH_RESTORE" else qm
  ```
- **진단:**
  1. `gc_full`은 이미 `GROWTH_FULL`로 Target C를 끝까지 실행한 **이후**의 객체였다. `start_target()`이 `rows["C"]`, `base_C`, `mapper`, `revised_outputs`, `local_gate_C`, `local_shared_C`는 초기화했지만, **`self.rng` 상태, `self.node_counter`, `self.growth_trace`, `self.revision_events`는 C 실행 흔적이 남은 상태**에서 복제되었다.
  2. `Q_PATH_RESTORE`는 차단된 경로를 실제 복구한 것이 아니라 단순히 `STRUCT_GUIDED_Q` 모드를 동일 인자로 재실행한 것이었다.
- **H008 해결책:**
  1. 모든 Core와 비교군에 `seal_b_checkpoint()` / `branch_from_b_checkpoint()`를 구현해 Stage B 종료 직후의 가중치·노드·의존 그래프·실패 기억·`rng.bit_generator.state`·내부 카운터·경험 해시 전체를 SHA-256으로 봉인하고, 모든 Target C/D 및 질문 비교군이 **동일한 B 종료 봉인 체크포인트 해시**에서 분기함을 런타임 `assert`로 강제한다.
  2. `Q_PATH_BLOCK`은 질의 점수 계산에서 구조-불일치 및 실패기억 의존 경로의 라이브 게이트 플래그(`query_struct_path_enabled=False`)를 명시적으로 차단하고, `Q_PATH_RESTORE`는 차단 상태의 인스턴스에서 해당 플래그를 실제 복구(`restore_query_struct_path()`)한 뒤 실행하여 순수 재실행과 구별한다.

---

## 3. 정보 경계 감사 — 계획기 `family` 인자 누출 (Section 3.3) — **CONFIRMED LEAK**

- **실제 코드 위치:**
  - `p18_wdg02_h007/core.py:1174,1177`: `def plan_goal_action(self, x, goal_idx, family, ...): if family in ("W5_B", "W5_E"):`
  - `p18_wdg02_h007/rivals.py:236,238`: `def plan_goal_action(self, x, goal_idx, family, ...): if family in ("W5_B", "W5_E"):`
  - `p18_wdg02_h007/study.py:257,260`: `model.plan_goal_action(x, g_idx, family, ...)`
- **진단:** H007의 AST import 검사는 `world`/`evaluator` 미임포트만 검증했을 뿐, 실행 조정자(`study.py`)가 **세계군 이름(`family`) 문자열을 학습기·기준선의 계획기에 직접 전달**하여 보상 가중치를 분기하는 정보 경계 결함을 잡아내지 못했다.
- **H008 해결책:**
  1. `evaluator.py`의 `goal_start`가 세계군 이름 없이 **공개 수치 목표 스펙**(`reward_weights: [w0, w1, w2, w3]`, `target: 0.85`, `horizon: 3`)만 반환한다.
  2. `core.py`와 `rivals.py`의 모든 공개/내부 메서드 서명에서 `family` 인자를 **완전 제거**하며, `test_h008.py`에 AST 함수 인자 감사 + 런타임 페이로드 감사 테스트를 추가해 평가자 가족명·참 구조·정답 의존성·변화 시점이 학습·질문·계획 경로로 절대 유입되지 않음을 자동 검증한다.

---

## 4. 보호 시드 `771105` 노출 이력 및 신규 H008 시드 사전 감사 (Section 3.4)

- **`771105` 노출 경로 및 이력:**
  - 원출처: `results/v07_seed_registry.json` -> `.confirmation[17].planning_env_seeds` (과거 v07 확인 시드 목록에 포함).
  - 노출 경위: H007 초기 시드 점검이 주요 레지스트리만 검사하고 `results/v07_seed_registry.json`을 누락하여 `_runs/phase1_v1/W5_A_771105`에서 1회 실행됨. 이후 전수 감사에서 적발되어 H007 주 36세계 패널에서 격리(`771108`로 대체)되었으며, 원시 실행 기록은 H007 Drive ZIP 아카이브에 보존됨.
  - **권고:** 기존 보호 원장(`results/v07_seed_registry.json`)은 임의로 수정하지 않되, 향후 모든 블라인드 확증 평가에서 `771105`가 재사용되지 않도록 **신규 H008 격리 목록(`evidence/EXPOSED_SEED_QUARANTINE.json`)**에 공식 등재하여 차기 확증 시드 감사기가 이를 자동 차단하도록 한다.
- **H008 신규 개발 시드 사전 감사:**
  - H008 예약 범위 `880000..889999`를 저장소 전체 1,709개 JSON 파일(3,633개 기존 시드 키, `results/v07_seed_registry.json` 포함)과 사전 대조한 결과 **중복 0건**을 확인했다.
