# ProtoMind-Growth — P18-M0: Unified Core Capability Accumulation 독립 연구 및 확증 보고서

- **연구 코드명**: `P18-M0 — Unified Core Capability Accumulation`
- **Git 브랜치**: `research/ag-p18-core-integration-m0`
- **기준 커밋**:
  - P18-v8: `60dac056c1ee5c43681c0433990f4f3f85262969` (`research/ag-p18-core-v8`)
  - P18-v9-E2: `73cc299d00e691bf1aea95a919aa2f60f40eb839` (`research/ag-p18-core-v9-e2`)
  - 독립 감사 근거: `PROTOMIND_INDEPENDENT_SCIENTIFIC_AUDIT_20261122_KO.md` (Argon 2026-11-22)
- **격리 실행 경로**: `C:\pm-ag-p18-m0` (CPU 최대 2워커·워커당 1스레드; 기존 v5~v9, 공식 E0 `SCIENTIFIC_HOLD`, ResearchMemory, Cycle 15, AI-Edison/Codex, Track A/B 무수정)
- **최종 단발 독립 확증 판정**: **`11 / 12 GATES PASS` (`G10_adv_null_robustness` FAIL 보존), `12 / 12` 주 Holm-Bonferroni 대조 통과 ($p_{\text{Holm}} = 0.00120$)**

---

## 요약 결론 (Executive Summary)

> **핵심 연구 질문**: *"기존에 학습한 1D 관계를 발견·수정·보존하는 능력과 새롭게 획득한 2D 관계 합성 능력이 하나의 ProtoMind Core (`UnifiedInquiryCore`) 안에서 동시에 작동하고 실제로 누적되는가?"*

**독립 확증 판정: `PARTIAL-HIGH SUCCESS (11/12 GATES PASS — 기능 누적·수정·보존·계획·일반화는 강력히 입증되었으나, 적대적 선택 편향 Null에서 2D 안전성 회귀 1건 확인 및 보존)`**

1. **능력 누적 입증 (`H-CUM`, `G1 PASS`)**: 84개 독립 혼합 1D+2D 확증 세계에서 단일 인스턴스 `UnifiedInquiryCore` (`U_FULL`)는 **Phase-1 1D 정확 발견 `96.4%`, 2D 정확 발견 `88.1%`, 동일 세계 동시 발견(`1D+2D`) `85.7% (72/84)`**를 달성했다. 동일 세계 페어드 기준선인 `V8_ONLY`(1D `84.5%`, 2D `0.0%`, 동시 `0.0%`) 및 `V9_E2_ONLY`(1D `90.5%`, 2D `79.8%`, 동시 `75.0%`) 대비 **기존 1D 및 2D 능력 모두 회귀 없이 오히려 유의하게 개선**되었다(`p1_mse_A`: `0.0195` vs `0.0790`, $p = 0.0030$; `p1_mse_B`: `0.0318` vs `0.0774`, $p = 0.0049$).
2. **선택적 구조 수정 입증 (`H-REV`, `G2·G3·G4 PASS`)**: 60개 실제 변화 세계에서 `U_FULL`은 Phase-2 변화 법칙 복구율 **`83.3% (50/60)`** 및 구조 변화(`AND→XOR`, `XOR→AND`, `SENSOR_SWAP`) 복구율 **`83.3% (30/36)`**를 달성했다(`ShMSE = 0.06039`). 정적 `V9_E2_ONLY`(`0.44505`), `U_NO_STRUCTURAL_REVISION`(`0.61192`), 모수 고정 `U_PARAM_ONLY`(구조 변화 `0.3053` vs `0.0749`), 그리고 v8+v9 외부 결합 이중 전문가 기준선 **`U_DUAL_EXPERT`(`0.27942`)를 모두 $p_{\text{Holm}} = 0.00120$으로 압도**하면서 CPU 시간은 `U_DUAL_EXPERT` 대비 **10.9배 절감**(`1.41s` vs `15.39s`)했다.
3. **기능적 지식 보존 입증 (`H-RET`, `G5·G6 PASS`)**: 분모를 엄격히 분리한 결과, 60개 변화 세계 중 Phase-1에서 무관 법칙이 승인된 `55/60 (91.7%)` 세계에서 **조건부 기능 보존 `54/55 = 98.18%` (CI95 `[90.28%, 99.95%]`)**, **전체 세계 기준 발견·보존 결합률 `54/60 = 90.00%`**, 불필요 수정 `1/55 (1.82%)`, 잘못된 철회 `0/55 (0.00%)`를 기록했다. 무변화(`NO_SHIFT`)·잡음변화(`NOISE_SHIFT_ONLY`) 24개 세계에서는 거짓 수정 `2/24 (8.33%)`, 거짓 철회 `0/24 (0.00%)`, 양 법칙 예측 유지율 **`22/24 (91.67%)`**를 달성했다.
4. **수정 지식의 인과적 계획 재사용 및 결합 성공 (`H-PLAN`·`H-JOINT`, `G7·G8 PASS`)**: 미경험 Phase-3 목표에서 `U_FULL(ALLOW)`의 변화 법칙 목표 성공률은 **`70.6%`**로, 수정 전 오래된 모델 교체(`REPLACE_STALE = 10.2%`) 및 수정 모델 제거(`DROP_REVISED = 1.25%`)를 압도했으며($p_{\text{Holm}} = 0.00120$), 무관 법칙 목표 역시 `ALLOW 90.2%` vs `BLOCK_UNAFFECTED 0.0%`로 분리 입증되었다. 전체 84개 적격 세계 기준 엄격 **`JointSuccess`**는 **`U_FULL = 64.29% (54/84)`**로 `V9_E2_ONLY (15.48%)`, `U_DUAL_EXPERT (10.71%)`, `V8_ONLY (0.00%)`를 압도했다($p_{\text{Holm}} = 0.00120$).
5. **표준 Null 통과 (`G9 PASS`) vs 적대적 선택 편향 Null 실패 보존 (`G10 FAIL`)**:
   - **표준 Null 300세계**: 오승인 **`0/300`**, 거짓 수정 **`0/300`** (단측 95% Clopper-Pearson 상한 **`0.009936 <= 0.01`**).
   - **6-레짐 적대적 Null 120세계 (`20×6`)**: 5개 레짐(`AUTOCORRELATED`, `CONFOUNDED_LIN`, `HEAVY_TAIL`, `HETEROSCEDASTIC`, `NONSTATIONARY`)은 **`0/100`**이었으나, **`ADV_SELECTION_BIAS`에서 거짓 2D 승인 `2/20 (10.0%)`**이 발생하여 전체 2D 오승인율이 **`2/120 = 1.667%`**로 사전등록 `G10` 기준(`<= 1.0%`)을 초과 실패했다(1D 오승인 `0/120`, 거짓 수정 `0/120`). **이 실패는 사후 재실행·시드 교체·기준 완화 없이 그대로 보존하며**, 원인은 2D `de la Peña` 승인 임계값을 v9의 `50.0`에서 `25.0`으로 완화하고 `p_cand` 상한을 `0.14 → 0.16`으로 높인 통합 조정으로 특정되었다. 이는 M1(Depth-2) 진입 전 반드시 해결해야 할 선행 안전 과제다.

---

## 1. Phase A — v8 / v9 기능 단절 독립 코드 감사 및 부정 결과 재분석

원천 코드 감사 산출물: [phase_a_m0_audit.json](file:///C:/pm-ag-p18-m0/p18_m0_unified/artifacts/phase_a_m0_audit.json)

### 1.1 `p18_v8/core_v8_1.py` vs `p18_v9_e2/core_e2.py` 8대 축 비교 감사

AST 정적 분석 결과 `E2SynthesisCore`는 `SelfInquiryCoreV8`을 상속하지 않으며(`v9_inherits_v8 = False`), `core_e2.py` 내 `CONTESTED`, `RETRACTED`, `_try_local_cut_calibration` 심볼 출현 횟수는 **0건**이다. 단, 이는 정적 E2 프로토타입의 과학적 유효성 자체를 부정하는 것이 아니라, v8의 동적 반례 수정·보존 계층이 v9으로 계승되지 못한 **아키텍처 단절**을 확인한 결과다.

| 감사 축 | v8 (`SelfInquiryCoreV8`) 구현·시험 | v9 (`E2SynthesisCore`) 구현·시험 | 공통 / 의미 동일 메커니즘 | v9 정적 제외 항목 | M0 통합 필수 요구 |
|---|---|---|---|---|---|
| 1. 1D/2D 발견 | 1D 임계값(`fit_joint_ols_threshold`)만; 2D 없음 | 1D(`40/40`) + 2D(`PARTITION_2D`, `PRODUCT_2D`, `97/120`) | 잔차 분산 기반 탐색 + LOO/CV 선별 | 연쇄 Law1→Law2 발견 | 단일 `observe()` 원장에서 1D+2D 동시 발견 |
| 2. 후보 잠금 | `locked_tests` + `alpha_k` 오류 지출 | `locked_candidates` (`max_1d=8, max_2d=12`) | 탐색 적합과 전향 검정 간 파라미터 동결 | 단일 claim 내 복수 Hold 후보 경쟁 | Discovery 잠금 + Live 비덮어쓰기 Hold 풀 |
| 3. 질문·행동 | `SCOPE_LIMIT`, `BOUNDARY_CHECK`, `CUT_REFINE`, `REFUTATION` + 1D 조향 | `COMPOSITE_2D_DISCRIMINATION` + 2센서 사분면 조향 | 오라클 없는 내부 수치 질문 및 능동 조향 | `BOUNDARY_CHECK`, `CUT_REFINE`, `REFUTATION` | 1D·2D·경계·반증 통합 질문 생성기 |
| 4. 전향 승인·예산 | 매칭시간 쌍차 $W_k$ + 쌍대 $t$/de la Peña | 1D $W_k$ + 2D 제곱오차차 $D_k$ 쌍대 $t$/de la Peña | 쌍대 모수($t$)·비모수(de la Peña) e-process | Phase-2 페어드 개선 수정 게이트 | 통합 1D+2D 예산 + Hold-vs-Live 수정 게이트 |
| 5. 반례·구조 수정 | `ACTIVE→CONTESTED→REVISED/RETRACTED`, 국소 보정, 페어드 거부권 (`48.4%`) | **미구현 (0행)** | 없음 (핵심 기능 단절) | 동적 반례 수정 계층 전체 | 1D+2D 공통 4분류(잡음/경계/모수/구조) 생명주기 |
| 6. 기능적 보존 | 조건부 `44/44`, 전체 `44/64`, 엄격 `42/44` | 정적 세계만(미시험) | Claim별 키 격리 (자기 오파괴만 방지) | 비정상/잡음 변화 하 보존 | 공유 센서·공유 행동·`NOISE_SHIFT_ONLY` 하 무관 법칙 보호 |
| 7. 계획 재사용 | 연쇄 조향 + BFS (`ALLOW 43.0%` vs `DENY 0.4%`) | 깊이-4 BFS (`ALLOW 74.6%` vs `DROP_2D 45.8%`) | `predict_next_state()` 기반 BFS 롤아웃 | 수정 모델 vs 오래된 모델(Stale) 대조 | 단일 예측 API + 5종 인과 개입(`ALLOW/DROP/STALE/BLOCK/SHUFFLE`) |
| 8. 체크포인트·출처 | 비트 일치 복원, `revision`, `parent_revision`, `retrieval_log` | 비트 일치 복원, `HUMAN_PRIOR_GRAMMAR`, `synthesis_log` | 결정론 JSON 스냅샷 + SHA-256 | 불변 Snapshot 이력, `concept_id`, `depends_on` | `KnowledgeRecord` (Live/Hold/Snapshot + M1 준비 필드) |

### 1.2 Phase A1 — v8 부정 결과 원시 데이터 재분석

`p18_v8/artifacts/CONFIRMATION_RESULT_V8.json` 원시 레코드 재계산 결과:
- **`SHIFT_CUTOFF = 8/27 (29.63%)`** (`SHIFT_INVERT = 13/19 = 68.42%`, `SHIFT_SENSOR = 10/18 = 55.56%`): 실패한 19개 `SHIFT_CUTOFF` 세계에서도 평균 **`11.63`건의 반증 질문**과 **`0.421`건의 페어드 거부권(`p2_paired_vetoes`)**이 발생했다. 즉, 탐지 자체가 실패한 것이 아니라 60스텝 예산 내 보수적 페어드 문턱(`mean_gain >= 0.16`)과 불일치 대역(old cut과 new cut 사이) 집중 탐색 부재가 복구율을 끌어내렸다.
- **무관 지식 보존 분모 분리**: 전체 적격 세계 `64`개 중 Phase-1 발견 `44/64 (68.75%)`, 조건부 기능 보존 **`44/44 (100.0%)`**, 전체 세계 기준 발견·보존 결합률 **`44/64 (68.75%)`**, 엄격 revision 불변 `42/44 (95.45%)`, 불필요 revision `2/44 (4.55%)`.
- **`A_REUSE_BLOCK_QGEN` 역전 재검정 (사후 다중지표 관측)**: 64개 세계 양측 페어드 순열 검정(미보정) 결과 `p1_both_laws` ($+0.0625, p = 0.384$), `p2_recovery` ($+0.1094, p = 0.094$), `p2_mse` ($+0.03385, p = 0.302$), `p2_goal` ($+0.0477, p = 0.277$)로 **4개 지표 모두 미보정 $p < 0.05$에도 도달하지 않았다**. 즉, v8의 `BLOCK_QGEN` 역전은 인과적 우위가 확증된 현상이 아니라 사후 다중지표 변동이며, 본 연구 Phase B-3에서 직접 분해 진단했다.

### 1.3 Phase A2 — 통합 1D+2D+수정 게이트 통계 안전성 감사 (`N = 400` trials/시나리오)

| 시나리오 | $t$-only (`>=2400`) FP | de la Peña-only (`>=50`) FP | 쌍대 게이트 FP | 이론 보장 vs 경험적 한계 |
|---|---|---|---|---|
| `S1_GAUSSIAN_H0_LOCKED` | `0.0000` | `0.0000` | **`0.0000`** | **이론적 anytime-valid 보장** ($H_0^{\text{locked}}$, 조건부 대칭) |
| `S2_HEAVY_TAIL_STUDENT_T3` | `0.0000` | `0.0000` | **`0.0000`** | **이론적 보장** (de la Peña 분포무관 대칭성) |
| `S3_HETEROSCEDASTIC_SYMM` | `0.0000` | `0.0000` | **`0.0000`** | **이론적 보장** (자기정규화 슈퍼마팅게일) |
| `S4_TRUE_1D_IMPERFECT_LOCK_BIAS` | `0.0000` | `0.0025` | **`0.0000`** | **경험적만** ($H_0^{\text{locked}} \neq H_0^{\text{1D-suffices}}$) |
| `S5_AR1_AUTOCORRELATED_0_7` | `0.0525` | `0.0800` | **`0.0525`** | **이론 보장 불가 (경험적 위험 노출)** |
| `S6_20_LOCKS_BUDGET` (약한 문턱 `100/10` vs 합집합 강화 `2400/50`) | — | — | `0.0175` → **`0.0000`** | 통합 잠금 수 증가 시 문턱 합집합 예산 필수 |
| `S7_NOISE_SHIFT_STD_0.055` (선택적 `0.22`) | — | — | **`0.0000`** | 경험적 잡음-반례 분리 안전성 |

> **통계적 공시**: 본 연구는 전향적 검증이라는 이유만으로 이론적 anytime-valid FWER를 자동 주장하지 않는다. 수학적으로 증명된 범위는 조건부 대칭 영가설 $H_0^{\text{locked}}$ 하의 `de la Peña` 슈퍼마팅게일과 유한 잠금 합집합 경계뿐이며, AR(1)·선택 편향·불완전 1D 잠금·Phase-2 수정 게이트는 **경험적 안전성**으로만 공시한다.

---

## 2. 단일 통합 Core 설계 (`UnifiedInquiryCore`) 및 공유 실행 경로

구현 파일: [core_unified.py](file:///C:/pm-ag-p18-m0/p18_m0_unified/core_unified.py), IPC 격리: [core_worker_ipc_m0.py](file:///C:/pm-ag-p18-m0/p18_m0_unified/core_worker_ipc_m0.py)

1. **단일 상태·관측 원장**: 모든 1D 및 2D 후보는 동일한 `observe(next_obs)` 스트림이 갱신하는 `self.transitions[a]` 및 온라인 충분통계량(`dyn_n..dyn_syy`)만 읽는다. 감쇠율 $\alpha$는 하드코딩(`0.85`)하지 않고 정적(quiet) 행동들의 중앙 OLS 기울기에서 온라인 추정하여 환경 감쇠율 변화($\alpha \in [0.72, 0.92]$)에 그대로 적응한다.
2. **공통 `KnowledgeRecord` 관계 메모리 (Live / Hold / Snapshot 3계층)**:
   - 모든 1D(`THRESHOLD_1D`)·2D(`PARTITION_2D`, `PRODUCT_2D`) 지식은 동일한 레코드 규약을 따른다: `concept_id`, `rule_id`, `status`, `revision_id`, `parent_revision`, `provenance`, `human_prior_grammar` vs `core_determined_elements`, `validity_scope`, `depends_on` (M1 Depth-2 준비), `live_model`, `hold_candidates` (기존 Live를 덮어쓰지 않고 전향 검증), `snapshot_history` (과거 버전 불변 스냅샷), `prospective_evidence`, `reuse_log`.
   - 단순 `action:target` 단일 덮어쓰기 딕셔너리와의 차이 검증: M0에서는 출력 `(action, target)`당 활성 `live_model` 1개로 충분하나(`SHARED_ACTION` 충돌 세계에서도 동일 행동의 서로 다른 두 타깃 `a:t_A`와 `a:t_B`를 충돌 없이 동시 학습·수정함), 수정 검증 중 기존 `live_model`을 보존하는 `hold_candidates` 리스트와 `REPLACE_STALE`·감사 추적을 가능하게 하는 `snapshot_history`가 필수적임을 기능 충실도 테스트(`test_p18_m0.py`, `5/5 PASS`)로 확인했다.
3. **통합 생명주기 및 4종 오차 분리**:
   - `PROPOSED → LOCKED → APPROVED → CONTESTED → HOLD_LOCKED → REVISED / RESTORED / RETRACTED`.
   - **잡음**(`NOISE_SHIFT_ONLY` $\sigma=0.055$)은 깊은 오차 임계(`err_sq >= 0.22`)로 차단하고, **단순 경계 오차**는 전체 이력 MSE `< 0.028` 조건 하 국소 보정(`_try_local_cut_calibration`)으로 무수정 처리하며, **진짜 모수·구조 변화**는 `CONTESTED → HOLD_LOCKED`에서 `Hold vs Live` 전향 쌍대 비교를 통과할 때만 `REVISED`로 승격한다.
   - `CONTESTED` 구간에서 외부 사분면이 여전히 기존 법칙과 일치할 때만(`outer_mse < 0.14`) 중앙 대역(`[-0.36, +0.36]`) 집중 탐색을 발동해, `SHIFT_CUTOFF` 복구력을 높이면서도 구조 변화(`AND→XOR`, `SENSOR_SWAP`) 탐색 희석을 방지한다. 비조향 센서(예: `SHIFT_SENSOR_SWAP`의 수동 변수 `s_c`)가 포함된 후보에 대해서는 현재 실제 관측값 `obs[s_c]`를 고정한 채 조향 가능 센서의 최대 불일치 사분면으로 조향한다.
4. **단일 예측·질문·계획 경로**: 하나의 `UnifiedInquiryCore` 인스턴스가 `prepare() → act() → observe()` 및 `predict_next_state() → plan_goal_action()`을 수행한다.

---

## 3. Phase B 개발 절제·충돌·진단 실험 요약 (`phase_b_dev_m0_v1/v2.json`)

개발 단계에서는 28개 혼합 1D+2D 세계 × 9개 비교군(`v1 → v2` 개선 이력 전량 보존), `SHARED_ACTION` 충돌(14세계), `2D+2D`(10세계), `SHIFT_CUTOFF` 5전략 진단(14세계), `QGEN` 역전 분해, Phase 11 일반화(28세계), 개발 Null(30+60세계)을 선행 수행했다.

### 3.1 통합 충돌(`SHARED_ACTION`) 및 `2D+2D` 개발 절제 결과 (`v2`)

| 환경 절제 | 모델 | P1 동시 발견(`Both`) | P2 변화 복구(`ShRec`) | 결합 성공(`JointSuccess`) |
|---|---|---|---|---|
| **`SHARED_ACTION` (14w, 동일 행동이 1D `t_A`+2D `t_B` 동시 영향 + 잡음 함정)** | **`U_FULL`** | **`85.7%`** | **`80.0%`** | **`64.3%`** |
| `SHARED_ACTION` (14w) | `U_DUAL_EXPERT` | `71.4%` | `30.0%` | `42.9%` |
| `SHARED_ACTION` (14w) | `V9_E2_ONLY` | `71.4%` | `0.0%` | `14.3%` |
| `SHARED_ACTION` (14w) | `V8_ONLY` | `0.0%` | `20.0%` | `0.0%` |
| **`2D_PLUS_2D` (10w, 두 2D 법칙 공존)** | **`U_FULL`** | **`90.0%`** | **`90.0%`** | **`50.0%`** |
| `2D_PLUS_2D` (10w) | `U_PARAM_ONLY` | `90.0%` | `30.0%` | `10.0%` |
| `2D_PLUS_2D` (10w) | `V9_E2_ONLY` | `60.0%` | `20.0%` | `0.0%` |

### 3.2 `SHIFT_CUTOFF` 5전략 집중 진단 (10 `SHIFT_CUTOFF` + 4 `NO_SHIFT` 개발 세계)

| 전략 | `SHIFT_CUTOFF` 복구율 | P2 MSE | 평균 수정 지연 (steps) | 무관 보존율 | `NO_SHIFT` 거짓 수정률 | `JointSuccess` |
|---|---|---|---|---|---|---|
| `LOCAL_CALIB_ONLY` | `0.0%` | `0.26628` | `—` | `100.0%` | `0.0%` | `28.6%` |
| `CONSERVATIVE_PAIRED` (v8 유사 보수 게이트) | `40.0%` | `0.18296` | **`180.5`** | `100.0%` | `0.0%` | `28.6%` |
| `FULL_STRUCTURAL` | `40.0%` | `0.14974` | `78.4` | `88.9%` | `0.0%` | `42.9%` |
| `ADAPTIVE_BUDGET` (`U_FULL` 기본) | `30.0%` (확증 12w: **`66.7%`**) | `0.19105` (확증: `0.0771`) | **`69.3`** | `88.9%` (확증: `98.2%`) | `0.0%` | `42.9%` |
| `POWER_CONDITIONED_HOLD` | `40.0%` | `0.18165` | `71.7` | `88.9%` | `0.0%` | `42.9%` |

- **원인 규명**: `LOCAL_CALIB_ONLY`는 큰 임계값 이동($-0.35 \to +0.35$)에서 전체 이력 충돌로 인해 0% 복구되며, `CONSERVATIVE_PAIRED`는 중앙 대역 집중 탐색 없이 보수적 문턱만 고수하여 평균 수정 지연이 **`180.5`스텝**까지 늘어났다(v8 60스텝 예산에서 `8/27 = 29.6%`로 붕괴한 정확한 원인). 중앙 불일치 대역 탐색과 적응적 검증 예산을 결합하자 수정 지연이 **`69.3`스텝으로 2.6배 단축**되었고, 독립 확증 `SHIFT_CUTOFF` 12세계에서는 **`66.7% (8/12)`**로 v8 대비 2배 이상 회복되었다.

### 3.3 `QGEN` 역전 원인 분해 (`U_FULL` vs `U_QGEN_REUSE_OFF`, 28 개발 세계)

| 지표 | `v1` `U_FULL` (무조건 중앙탐색) | `v1` `U_QGEN_REUSE_OFF` | `v2` `U_FULL` (외부일치 조건부 중앙탐색) | `v2` `U_QGEN_REUSE_OFF` |
|---|---|---|---|---|
| 질문 트리거 다양성 (고유 유형 수) | `9.86` | `6.07` | `9.29` | `6.07` |
| 선행 법칙 QGEN 참조 횟수 | `194.9` | `0` | `216.7` | `0` |
| Phase-1 동시 발견률 (`Both`) | `85.7%` | `85.7%` | **`92.9%`** | `85.7%` |
| 구조 변화 복구율 (`StRec`) | `50.0%` | **`75.0%`** (역전 재현!) | `66.7%` | **`83.3%`** |
| 변화 법칙 MSE (`ShMSE`) | `0.1275` | `0.1199` | **`0.0617`** | `0.0721` |
| 평균 수정 지연 (steps) | `78.5` | `87.1` | **`84.9`** | `87.5` |
| 전체 결합 성공 (`JointSuccess`) | `42.9%` | **`57.1%`** (역전 재현!) | `60.7%` | **`64.3%`** (+1세계) |

- **정직한 원인 진단**: `v1`에서 v8의 `BLOCK_QGEN` 역전이 그대로 재현되었다(`JointSuccess 42.9% vs 57.1%`). 원인은 선행 법칙의 임계값을 참조하는 중앙 대역 탐색(`REFUTATION_CUT_BAND`)이 구조 변화(`AND→XOR`, `SENSOR_SWAP`)에도 무조건 끼어들어 외부 사분면 탐색을 희석했기 때문이다. `v2`에서 외부 사분면 일치 조건(`outer_mse < 0.14`)을 걸자 `U_FULL`이 동시 발견(`92.9%` vs `85.7%`), 변화 MSE(`0.0617` vs `0.0721`), 수정 지연(`84.9` vs `87.5`), 전체 보존(`100%` vs `90%`)에서 우위를 되찾았으나, **맹목적 균등 사분면 감시(`U_QGEN_REUSE_OFF`)가 `StRec`(`83.3%` vs `66.7%`)과 `JointSuccess`(`+1`세계)에서는 여전히 소폭 우위를 보였다**. 즉, 선행 지식의 질문 생성 재사용은 모든 지표에서 무조건 유익하지 않으며 균등 탐색과의 균형이 필수적이다.

---

## 4. Phase C 사전등록 동결 및 Phase D 단발 독립 확증 결과

동결 매니페스트: [CONFIRMATION_FREEZE_M0.json](file:///C:/pm-ag-p18-m0/p18_m0_unified/artifacts/CONFIRMATION_FREEZE_M0.json) (`freeze_manifest_sha256`: `bbc13eff8c4597eeb683a0a910f7970633635214d8f53634818f455501aa7ef5`)
확증 원시 결과: [CONFIRMATION_RESULT_M0.json](file:///C:/pm-ag-p18-m0/p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json)

- **신규 암호학적 확증 시드**: `[7*10^12, 8*10^12)` 범위 **532개** (주 혼합 84 + 일반화 28 + 표준 Null 300 + 적대적 Null 120). 기존 v5~v9 확증 시드 **2,052개** 및 개발 시드와 **중복 `0건`** 검증 완료.
- **사전 검정력 계획 (`0.75×` 보수적 축소, 최악 Holm $\alpha/12 = 0.00417$)**: 12개 주 대조 전부 최악 Holm 검정력 **`0.9728 ~ 1.0000`** (`underpowered_contrasts = []`).
- **단발 실행 결과**: 총 실행 시간 `1,613.8초`, **`11 / 12 GATES PASS`** (`G10_adv_null_robustness` FAIL), **`12 / 12` 주 Holm-Bonferroni 대조 통과 ($p_{\text{Holm}} = 0.00120$)**.

### 4.1 84개 독립 확증 세계 (`12 × 7` 변화 유형) — 7개 주 비교군 종합표

| 모델 | P1 1D (`Law A`) | P1 2D (`Law B`) | P1 동시 (`Both`) | P2 변화 복구 (`ShRec`, 60w) | 구조 변화 복구 (`StRec`, 36w) | P2 변화 MSE (`ShMSE`) | 무관 조건부 보존 (`UnCondR`, CI95) | 무관 전체 보존 (`UnAllR`, /60) | 무변화 거짓수정 (`InvFRev`) | Phase-3 목표 (`ALLOW`) | **`JointSuccess` (전체 84w)** | CPU/세계 | 메모리 레코드 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`U_FULL`** | **`96.4%`** | **`88.1%`** | **`85.7%`** | **`83.3%`** | **`83.3%`** | **`0.06039`** | **`98.2%`** `[90.3%, 100.0%]` | **`90.0%`** (`54/60`) | `8.3%` (`2/24`) | **`83.2%`** | **`64.3%` (`54/84`)** | `1.41s` | `2.00` |
| `V8_ONLY` | `84.5%` | `0.0%` | `0.0%` | `18.3%` | `11.1%` | `0.29215` | `100.0%` `[91.0%, 100.0%]` | `65.0%` (`39/60`) | `0.0%` | `43.2%` | `0.0%` (`0/84`) | `16.25s` | `0.95` |
| `V9_E2_ONLY` | `90.5%` | `79.8%` | `75.0%` | `1.7%` | `2.8%` | `0.44505` | `100.0%` `[93.6%, 100.0%]` | `93.3%` (`56/60`) | `0.0%` | `63.8%` | `15.5%` (`13/84`) | `0.66s` | `1.89` |
| **`U_DUAL_EXPERT`** | `95.2%` | `34.5%` | `33.3%` | `23.3%` | `16.7%` | `0.27942` | `100.0%` `[93.2%, 100.0%]` | `86.7%` (`52/60`) | `4.2%` | `65.6%` | **`10.7%` (`9/84`)** | `15.39s` | `2.50` |
| `U_NO_STRUCTURAL_REV` | `94.0%` | `89.3%` | `84.5%` | `1.7%` | `0.0%` | `0.61192` | `100.0%` `[93.5%, 100.0%]` | `91.7%` (`55/60`) | `0.0%` | `61.1%` | `22.6%` (`19/84`) | `0.97s` | `2.00` |
| `U_PARAM_ONLY` | `96.4%` | `89.3%` | `86.9%` | `31.7%` | `2.8%` | `0.20320` | `98.2%` `[90.3%, 100.0%]` | `90.0%` (`54/60`) | `8.3%` | `76.3%` | `40.5%` (`34/84`) | `1.09s` | `2.00` |
| `U_NO_2D_SYNTHESIS` | `52.4%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.34645` | `100.0%` `[87.2%, 100.0%]` | `45.0%` (`27/60`) | `0.0%` | `31.0%` | `0.0%` (`0/84`) | `1.26s` | `0.81` |

- **주목할 해석 (`U_FULL` vs `U_DUAL_EXPERT`)**: 외부에서 v8과 v9을 교대 실행하고 최근 오차로 라우팅한 `U_DUAL_EXPERT`는 (1) 2D 법칙에 구조 변화(`AND→XOR`, `XOR→AND`, 2D `SENSOR_SWAP`)가 발생할 때 v9은 수정이 불가능하고 v8은 2D 표현이 불가능해 **구조 변화 복구율 `16.7%`**, (2) 탐색 행동 예산이 두 전문가로 분산되어 Phase-1 2D 발견율도 `34.5%`로 급락했으며, (3) CPU 비용(`15.39s`)과 후보 평가량(`17,804`)·메모리(`2.50` 레코드)는 `U_FULL`(`1.41s`, `4,156`, `2.00`)보다 훨씬 비쌌다.

### 4.2 7개 변화 유형별 상세 확증 성적 (`12` 세계/유형)

| 변화 유형 | `U_FULL` 복구율 (MSE) | `U_FULL` `JointSuccess` | `U_DUAL_EXPERT` 복구 (`Joint`) | `V8_ONLY` 복구 | `V9_E2_ONLY` 복구 (`Joint`) | `U_PARAM_ONLY` 복구 (MSE) |
|---|---|---|---|---|---|---|
| `SHIFT_AND_TO_XOR` (구조) | **`100.0%`** (`0.0135`) | **`100.0%` (`12/12`)** | `0.0%` (`0.0%`) | `0.0%` | `0.0%` (`0.0%`) | `0.0%` (`0.2954`) |
| `SHIFT_XOR_TO_AND` (구조) | **`83.3%`** (`0.0929`) | `41.7%` (`5/12`) | `0.0%` (`0.0%`) | `0.0%` | `0.0%` (`0.0%`) | `8.3%` (`0.2356`) |
| `SHIFT_SENSOR_SWAP` (구조) | **`66.7%`** (`0.1184`) | `25.0%` (`3/12`) | `50.0%` (`8.3%`) | `33.3%` | `8.3%` (`0.0%`) | `0.0%` (`0.3849`) |
| `SHIFT_SIGN_INVERT` (모수) | **`100.0%`** (`0.0000`) | **`83.3%` (`10/12`)** | `25.0%` (`16.7%`) | `25.0%` | `0.0%` (`0.0%`) | `100.0%` (`0.0000`) |
| `SHIFT_CUTOFF` (임계값) | **`66.7%`** (`0.0771`) | `41.7%` (`5/12`) | `41.7%` (`25.0%`) | `33.3%` | `0.0%` (`0.0%`) | `50.0%` (`0.1000`) |
| `NO_SHIFT` (무변화) | `91.7%` (`0.0184`) | **`75.0%` (`9/12`)** | `66.7%` (`16.7%`) | `0.0%` | `100.0%` (`50.0%`) | `91.7%` (`0.0184`) |
| `NOISE_SHIFT_ONLY` (잡음만 증가) | `91.7%` (`0.0212`) | **`83.3%` (`10/12`)** | `83.3%` (`8.3%`) | `0.0%` | `100.0%` (`58.3%`) | `91.7%` (`0.0183`) |

### 4.3 Phase-3 목표 인과 개입 (`H-PLAN`, 60개 변화 세계 `U_FULL`)

| 인과 개입 조건 | 변화 법칙 목표 | 무관 법칙 목표 | 전체 목표 | 해석 |
|---|---|---|---|---|
| **`ALLOW`** (수정 후 활성 통합 기억) | **`70.63%`** | **`90.21%`** | **`80.42%`** | 수정된 1D/2D와 보존된 무관 법칙 모두 활용 |
| `REPLACE_STALE` (수정 전 P1 스냅샷 대체) | **`10.21%`** | — | `50.21%` | 오래된 법칙 사용 시 변화 목표 `60.4%p` 붕괴 ($dz=+1.515$) |
| `DROP_REVISED` (수정된 법칙 제거) | **`1.25%`** | — | `45.73%` | 수정 법칙 제거 시 `69.4%p` 붕괴 ($dz=+1.973$) |
| `BLOCK_UNAFFECTED` (무관 법칙 제거) | — | **`0.00%`** | `35.31%` | 무관 법칙 보존이 목표 성능의 직접 원인 ($dz=+4.176$) |
| `SHUFFLE` (센서 인덱스 무작위 치환) | — | — | **`21.04%`** | 단순 계획기 이득이 아닌 의미적 지식 기여 ($dz=+2.058$) |

### 4.4 12개 주 Holm-Bonferroni 대조 결과 (`12/12 PASS`)

| # | 대조 (`A` vs `B`) | $n$ | 평균 `A` | 평균 `B` | Cohen's $d_z$ | $p_{\text{Holm}}$ | 판정 |
|---|---|---|---|---|---|---|---|
| 1 | `H_CUM_P1Both: U_FULL vs V8_ONLY` | 84 | `0.8571` | `0.0000` | `+2.435` | `0.00120` | **PASS** |
| 2 | `H_CUM_P1LawBMSE: U_FULL vs U_NO_2D` | 84 | `0.0318` | `0.2815` | `+1.623` | `0.00120` | **PASS** |
| 3 | `H_REV_ShMSE: U_FULL vs V9_E2_ONLY` | 60 | `0.0604` | `0.4451` | `+1.169` | `0.00120` | **PASS** |
| 4 | `H_REV_ShMSE: U_FULL vs NO_REV` | 60 | `0.0604` | `0.6119` | `+1.498` | `0.00120` | **PASS** |
| 5 | `H_REV_StructMSE: U_FULL vs PARAM_ONLY` | 36 | `0.0749` | `0.3053` | `+1.111` | `0.00120` | **PASS** |
| 6 | `H_REV_ShMSE: U_FULL vs DUAL_EXPERT` | 60 | `0.0604` | `0.2794` | `+0.690` | `0.00120` | **PASS** |
| 7 | `H_PLAN_Goal: ALLOW vs REPLACE_STALE` | 60 | `0.7063` | `0.1021` | `+1.515` | `0.00120` | **PASS** |
| 8 | `H_PLAN_Goal: ALLOW vs DROP_REVISED` | 60 | `0.7063` | `0.0125` | `+1.973` | `0.00120` | **PASS** |
| 9 | `H_PLAN_Goal: ALLOW vs BLOCK_UNAFF` | 60 | `0.9021` | `0.0000` | `+4.176` | `0.00120` | **PASS** |
| 10 | `H_PLAN_Goal: ALLOW vs SHUFFLE` | 60 | `0.8042` | `0.2104` | `+2.058` | `0.00120` | **PASS** |
| 11 | `H_JOINT_All: U_FULL vs V9_E2_ONLY` | 84 | `0.6429` | `0.1548` | `+0.890` | `0.00120` | **PASS** |
| 12 | `H_JOINT_All: U_FULL vs DUAL_EXPERT` | 84 | `0.6429` | `0.1071` | `+0.978` | `0.00120` | **PASS** |

---

## 5. 소규모 환경 일반화 확증 (`Phase 11`, Core 코드 0줄 수정, `G11 PASS`)

| 일반화 변형 (각 14개 신규 확증 시드) | 모델 | P1 동시 (`Both`) | P2 복구 (`ShRec`) | 무관 조건부 보존 | 무변화 거짓수정 | Phase-3 목표 | **`JointSuccess`** |
|---|---|---|---|---|---|---|---|
| `GEN_PERMUTED` (독립 센서·행동 순열) | **`U_FULL`** | **`85.7%`** | **`80.0%`** | **`100.0%`** | **`0.0%`** | **`90.2%`** | **`78.6%`** |
| `GEN_PERMUTED` | `V9_E2_ONLY` | `57.1%` | `0.0%` | — | — | — | `0.0%` |
| `GEN_DYNAMICS_SHIFT` ($\alpha \in [0.72, 0.92]$, 잡음·초기분포 변경) | **`U_FULL`** | **`78.6%`** | **`80.0%`** | **`100.0%`** | **`0.0%`** | **`88.8%`** | **`57.1%`** |
| `GEN_DYNAMICS_SHIFT` | `V9_E2_ONLY` | `71.4%` | `0.0%` | — | — | — | `21.4%` |

---

## 6. Null·적대적 Null 안전성 확증 및 `G10 FAIL` 정직 분석

| Null 스위트 / 레짐 | 세계 수 | 거짓 1D | 거짓 2D | 거짓 승인 합계 | 거짓 수정 | 단측 95% Clopper-Pearson 상한 (`any`) | 평균 후보 평가 | 평균 잠금 | 평균 질문 | 평균 행동 |
|---|---|---|---|---|---|---|---|---|---|---|
| **`STD_NULL` (`G9 PASS`)** | **300** | **0** | **0** | **`0/300 (0.00%)`** | **0** | **`0.009936` ($\le 1\%$)** | `0.0` | `0.00` | `1.1` | `220` |
| `ADV_AUTOCORRELATED` | 20 | 0 | 0 | `0/20 (0.0%)` | 0 | `0.139108` | `287.8` | `0.05` | `9.2` | `220` |
| `ADV_CONFOUNDED_LIN` | 20 | 0 | 0 | `0/20 (0.0%)` | 0 | `0.139108` | `0.0` | `0.00` | `2.4` | `220` |
| `ADV_HEAVY_TAIL` | 20 | 0 | 0 | `0/20 (0.0%)` | 0 | `0.139108` | `4.5` | `0.00` | `3.5` | `220` |
| `ADV_HETEROSCEDASTIC` | 20 | 0 | 0 | `0/20 (0.0%)` | 0 | `0.139108` | `0.0` | `0.00` | `0.5` | `220` |
| `ADV_NONSTATIONARY` | 20 | 0 | 0 | `0/20 (0.0%)` | 0 | `0.139108` | `73.5` | `0.00` | `6.0` | `220` |
| **`ADV_SELECTION_BIAS` (`G10 FAIL` 원인)** | **20** | **0** | **2** | **`2/20 (10.0%)`** | **0** | **`0.282619`** | **`29,071.4`** | **`1.30`** | **`70.8`** | `220` |
| **적대적 Null 합계 (`G10 FAIL`)** | **120** | **0** | **2** | **`2/120 (1.667%)`** | **0** | **`0.051534`** | — | — | — | `220` |

- **`G10` 실패 원인 및 과학적 의의**: 5개 적대적 레짐(`0/100`)과 1D 승인(`0/120`), 거짓 수정(`0/120`)은 완전히 안전했으나, `ADV_SELECTION_BIAS`에서 `2/20` 거짓 2D 승인이 발생했다. `ADV_SELECTION_BIAS`는 관측-잡음 간 선택 편향을 주입하여 평균 `29,071`회 후보 평가와 `1.30`회 잠금을 유발하는데, 통합 과정에서 2D `de la Peña` 승인 문턱을 v9의 `50.0`에서 `25.0`으로 완화하고 `p_cand` 상한을 `0.14 → 0.16`으로 완화한 선택이 이 레짐에서 안전성 여백을 줄였다. 본 실패는 **사후 재실행 없이 그대로 보존**하며, M1 진입 전 2D 승인 문턱 복원(`ed >= 50`, `p_cand < 0.14`) 및 선택 편향 방어 검정 강화가 선행되어야 함을 명확히 기록한다.

---

## 7. 실패·제한 사항 및 다음 `P18-M1-Concept-Reification` 선행조건 평가

1. **현 M0의 정직한 제한 사항**:
   - `G10_adv_null_robustness` 실패(`ADV_SELECTION_BIAS 2/20`): 2D 승인 게이트의 선택 편향 방어 보강 필요.
   - `JointSuccess` 미달 세계(`30/84 = 35.7%`): 주 원인은 `SHIFT_SENSOR_SWAP`의 수동 센서 `s_c` 저빈도 사분면(복구 `66.7%`, `Joint 25.0%`)과 `SHIFT_CUTOFF`(복구 `66.7%`, `Joint 41.7%`)의 Phase-3 목표 성공률(`0.6875 < 0.75` 경계 미달)이다.
   - 표현 공간은 여전히 인간이 부여한 3종 일반 연산자 문법(`THRESHOLD_1D`, `PARTITION_2D`, `PRODUCT_2D`) 내부의 깊이-1(Depth-1) 함수이며, 신경망 기반 열린 표현 학습이나 대규모 슬롯 충돌(수십~수백 개 개념) 장기 기억은 아직 미검증이다.
2. **Depth-2 (`P18-M1-Concept-Reification`) 선행조건 충족 여부**:
   - **구조적 선행조건 (`MET`)**: `UnifiedInquiryCore` 단일 경로에서 1D+2D 동시 발견·수정·보존·계획이 누적 작동함을 입증했고, `KnowledgeRecord`에 `concept_id`, `depends_on`, `revision_id`, `parent_revision`, `provenance`, `validity_scope`, `Live/Hold/Snapshot`을 구현 완료했다.
   - **안전 선행조건 (`ACTION REQUIRED BEFORE M1`)**: Depth-2 개념 승격(`z1 = phi(s1, s2)`를 새 내부 입력 변수로 추가) 시 후보 공간이 확장되므로, M0에서 노출된 `ADV_SELECTION_BIAS` 거짓 2D 승인(`2/20`)을 차단하는 2D 게이트 강화(`ed >= 50`, `p_cand < 0.14`, 선택 편향 대응 교차검증)를 M1 착수 첫 게이트로 포함해야 한다.
   - **범위 경계 준수**: M0 결과는 Depth-2 개념 승격 능력을 입증하지 않으며, M1은 별도 독립 연구 계약으로 진행한다.

---

## 8. 기존 연구 보호, 공학 무결성, GitHub 및 SHA-256 해시 원장

- **기존 연구 보호 확인**: `git diff 73cc299d00e691bf1aea95a919aa2f60f40eb839 -- p18_self_inquiry p18_v6 p18_v7 p18_v8 p18_v9_e2 pm_autonomous` = **0바이트 변경**. 공식 E0 `SCIENTIFIC_HOLD`, ResearchMemory, Cycle 15, AI-Edison/Codex, Track A/B 미수정.
- **무누출·결정론·IPC 격리 (`G12 PASS`)**: AST 정적 감사 `clean = True (0 violations)`, 세계 식별·도달성 `7/7 PASS`, 84/84 세계 체크포인트 복원 **100% 비트 일치**, 6/6 확증 시드 서브프로세스 IPC 격리 **100% 격리·오라클 키 거부·비트 일치**([SUBPROCESS_IPC_AUDIT_M0.json](file:///C:/pm-ag-p18-m0/p18_m0_unified/artifacts/SUBPROCESS_IPC_AUDIT_M0.json)).

### SHA-256 검증 원장 (`verify_report_hashes_m0.py` 전수 검증 대상)

| 파일 / 매니페스트 항목 | SHA-256 |
|---|---|
| `p18_m0_unified/worlds_m0.py` | `22bb0cfa9db319f52a4eb76df004d85853abc2518ca8e0feed8d25f4c34a5c30` |
| `p18_m0_unified/core_unified.py` | `d13bffc319e2be69c0e0f0903f71263c62b884b04161dce6355587bd195abcfc` |
| `p18_m0_unified/core_worker_ipc_m0.py` | `38c951d836f34f0167805a28e784880daec366752b0c4b2660aadbaf01ae988c` |
| `p18_m0_unified/baselines_m0.py` | `b5ad51255b90d6a743f97d298f1b2b937ea2a0244fd147987f433b74223eaa69` |
| `p18_m0_unified/runner_m0.py` | `8acc51782403063340f5a1846a94dc818a5fb9de7012922880801052f4c7da1e` |
| `p18_m0_unified/analysis_m0.py` | `d4c5f1a35970ddbb678b6fac03feea73712f70bd078562b2e4add05642709f4e` |
| `p18_m0_unified/confirmation_m0.py` | `21a5be0119812bcad84f63e92bb01bb048e3684787accc78e8fbe253e551310a` |
| `p18_m0_unified/artifacts/phase_a_m0_audit.json` | `087bc1da09b1c8073b72b08b589da1182d9a9d1472eb42923d0048c5d163712e` |
| `p18_m0_unified/artifacts/phase_b_dev_m0_v1.json` | `76ad2644ec17ab3e58af05d8dd0ed07200b148e5e55fb05c9c1e704f4c9b6dc4` |
| `p18_m0_unified/artifacts/phase_b_dev_m0_v2.json` | `f405c1ec0b167b5485d90e7b942489b51406336dd0ddaf35c60eb2dc793369d4` |
| `p18_m0_unified/artifacts/CONFIRMATION_FREEZE_M0.json` | `cfa85eb32c8a102ce85c3a49b99406da4030269a72961208ed281ebfd1e84f94` |
| `p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json` | `f9a529422cb78b1c9439662f26be9af80a8e34bf07bbe4665c4a39feb66a1aae` |
| `p18_m0_unified/artifacts/SUBPROCESS_IPC_AUDIT_M0.json` | `e0a728142427b890423930c71ea2e9cf92905276d2c376af7158cee759db0298` |
| `freeze_manifest_sha256` (내부 정규 다이제스트) | `bbc13eff8c4597eeb683a0a910f7970633635214d8f53634818f455501aa7ef5` |
