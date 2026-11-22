# ProtoMind-Growth — P18-M0.1 Safe Unified Scientific Inquiry 최종 보고서

**작성일**: 2026-11-22  
**실행 브랜치 / 작업트리**: `research/ag-p18-core-m01-safety` (`C:\pm-ag-p18-m01`)  
**기준 동결 커밋 (무수정 보존)**: `898fa74c2797649e07e86887f5e77ce50da0bacc` (`research/ag-p18-core-integration-m0`)  
**이전 P18-M0 동결 판정 (영구 보존)**: `11/12 GATES PASS`, `G10_adv_null_robustness FAIL` (`ADV_SELECTION_BIAS` `2/20` 거짓 2D 승인) — **단 1바이트도 수정하지 않음**  
**P18-M0.1 단회 확증 판정**: **`10/12 GATES PASS` (`7/8 Holm-Bonferroni 유의`) — `S1 PASS`, `S2 PASS (경계 CI 명시)`, `S3 FAIL (3/4 게이트 통과; G8 1/16 상속 한계)`, `S4 PASS`, `S5 FAIL (G12 PASS; G11 M0 상속 동역학 전이 한계)`**

---

## 0. 핵심 연구 질문에 대한 직접적 답변

> **"ProtoMind는 기존 기능을 잃지 않고 실제 새로운 관계는 승인하면서, 선택 편향으로 만들어진 거짓 관계는 거부할 수 있는가?"**

**검증된 답변: 조건부 "예(안전성·인식론적 분리·핵심 통합 능력 비회귀는 확증, 다만 M0에서 상속된 2개 주변 경계 게이트 G8·G11은 미해결 잔존)"**

1. **거짓 관계 억제(S1 — PASS) 및 관측-인과 분리(S4 — PASS)**:  
   신규 920개 Null·적대적 Null·Hard Negative 세계 전체에서 **`C3_SAFE_FULL`의 거짓 2D 인과 승인은 `0 / 920 (0.000%)`**이었다.
   - `ADV_SELECTION_BIAS` **`0 / 370`** (양측 Clopper-Pearson 95% 상한 **`0.00992 <= 1.0%`**, 단측 상한 **`0.00806 <= 1.0%`**; 후보 잠금률 `mean_locks_2d = 1.03`, 후보 평가 `23,169회/세계`로 탐구 회피가 아닌 정상 탐구 하의 차단 입증).
   - `STD_NULL` **`0 / 370`** (양측 95% 상한 `0.00992 <= 1.0%`), 잔여 5종 적대적 Null **`0 / 100`** (통합 AdvNull `0 / 470`), `HN2~HN4` **`0 / 60`**.
   - 잠재 교란 관측 함정 `HN5_CONFOUNDED_PRED_VS_CAUSAL` (`n=20`): 동결 M0은 **`8 / 20 (40.0%)`**을 인과 기억으로 오승인했으나 `C3_SAFE_FULL`은 **`0 / 20 (0.0%)`**으로 차단하고 **`8 / 20 (40.0%)`**을 오라클 힌트 없이 **`PREDICTIVE_ONLY`**로 분리했다(대응 McNemar `p_raw = 0.00391`, `p_holm = 0.00781`).
2. **실제 새로운 2D 관계 승인(S2 — PASS, 경계 신뢰구간 투명 보고)**:  
   60개 Positive 2D 통제 세계에서 `C3_SAFE_FULL`은 **`52 / 60 (86.7%)`**(`POS_AND 90%`, `POS_BILINEAR 100%`, cold-start `POS_XOR 70%`)를 달성해 동결 M0(`55 / 60 = 91.7%`) 대비 점추정 차이 `-0.050`으로 사전등록 비열등 마진(`>= -0.05`)을 통과(`G5 PASS`)했다. 다만 대응 95% 신뢰구간이 `[-0.1056, +0.0056]`으로 하한이 `-0.05` 아래로 걸치므로 cold-start `POS_XOR`에서의 경미한 민감도 트레이드오프(`14/20` vs `16/20`)를 명시적 한계로 기록한다.
3. **기존 1D+2D 통합 능력 비회귀(S3 — 3/4 게이트 PASS, `G8 FAIL` 영구 보존)**:  
   56개 대응 `MixedRelationalWorld`에서 `C3_SAFE_FULL`은 **모든 지표에서 동결 M0과 동등 이상**이었다(`P1Both 91.1% vs 91.1%`, `P2 Shifted Recovery 77.5% vs 75.0%`, `Structural Recovery 83.3% vs 83.3%`, `Unaffected Cond. Retention 100.0% [39/39]`, `P3 Goal ALLOW 86.2% vs 84.8%`, `JointSuccess 64.3% vs 62.5%`). 다만 `G8`의 불변 오개정률(`<= 0.05`)에서 `1 / 16 (6.25%)`이 발생해 **`G8 FAIL`을 그대로 보존**했다(동결 M0은 동일 16세계에서 `2 / 16 = 12.5%`로, `C3`가 오개정을 절반으로 줄였으나 사전등록 기준 `0/16`에는 미달).
4. **일반화·결정성·서브프로세스 격리(S5 — `G12 PASS`, `G11 FAIL` 영구 보존)**:  
   AST 누수 감사(`clean=True`), `56/56` 체크포인트 비트-동일 재개, `6/6` 서브프로세스 IPC 비트-동일·모듈 격리는 모두 통과(`G12 PASS`)했다. 반면 `GEN_DYNAMICS_SHIFT` (`decay_alpha=0.72, obs_noise=0.025, BIASED_HIGH`, `n=14`)에서 `ShRec 60.0%`, `JointSuccess 42.9%`로 **`G11 FAIL`**이 발생했다. 사후 읽기 전용 대조 진단(`POST_HOC_DIAGNOSTIC`)에서 동결 M0 역시 동일 14세계에서 `ShRec 50.0%`, `JointSuccess 42.9%`로 확인되어, 이는 M0.1 안전 게이트 회귀가 아니라 **M0에서 상속된 강동역학-고잡음 전이 한계**임이 규명되었다.

---

## 1. 연구 격리, 보호 대상 무결성 및 시드 비중복 감사

- **보호 대상 무수정**: `git diff 898fa74c2797649e07e86887f5e77ce50da0bacc -- p18_m0_unified p18_v9_e2 p18_v8 p18_v7 p18_v6 p18_self_inquiry pm_autonomous` = **빈 출력 (0줄 변경)**.
- **동결 M0 결과 보존 검증**: `p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json` SHA-256 = `f9a529422cb78b1c9439662f26be9af80a8e34bf07bbe4665c4a39feb66a1aae` (동결 시점과 100% 일치).
- **시드 완전 분리**:
  - 기존 확증 시드 전수 점검: v5(`64`) + v6(`360`) + v7(`492`) + v8(`496`) + v9(`640`) + M0(`532`) = **총 2,584개**.
  - M0.1 개발 시드: `991001..999999` (Phase B-1/B-2/B-3/§6 및 단위 테스트 전용).
  - M0.1 확증 시드(`CONFIRMATION_FREEZE_M01.json`): `[8_000_000_000_000, 9_000_000_000_000)` 구간 **1,056개 고유 시드**, 기존 2,584개 확증 시드 및 전체 개발 시드와 **중복 `0`건**.
- **자원 제한**: 전 실험 CPU 최대 2워커, 워커당 1스레드(`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`) 준수.

---

## 2. Phase A (`FORENSIC_ONLY`) — M0 G10 실패 사후 포렌식 감사

> **경고 라벨 (`FORENSIC_ONLY`)**: 본 절의 재현은 동결 M0 확증 시드 20개(`ADV_SELECTION_BIAS`)에 대한 읽기 전용 사후 포렌식 분석이며, M0.1 성능 주장 근거로 절대 재사용하지 않았다.

### A1. 실패 2개 세계의 9단계 추적 결과 (`phase_a_forensic_m01.json`)

| 항목 | 실패 세계 #1 (`7231040977356`) | 실패 세계 #2 (`7860872983382`) |
|---|---|---|
| 승인 주장 / 연산자 | `3:2` / `PARTITION_2D(s3, s4)` | `5:0` / `PRODUCT_2D(s2, s5)` |
| 진실 조건부 평균 | 전 사분면 **`0.0`** (단 `(s_a>=0, s_b>=0)`에서만 분산 급증 `σ=0.75 vs 0.15`) | 전 사분면 **`0.0`** (동일 이분산 잡음 스파이크) |
| 오염된 잠금 1D 기준선(`base`) | `THRESHOLD_1D(s4, cut=0.149)`: **`m1 = +0.761`** (`m0 = -0.014`) | `THRESHOLD_1D(s5, cut=0.289)`: **`m1 = -0.445`** |
| 잠금 2D 후보(`cand`) 예측 | `[0.037, 0.013, -0.509, +1.508]` (`counts=[17,7,2,2]`) | 과적합 `PRODUCT_2D` 계수 |
| 전향적 방문 사분면 분포 | **`[3, 11, 0, 0]`** (`q=2, q=3` **0회 방문**!) | 저분산 영역 위주 편중 방문 |
| 승인 시점 통계량 (`et / ed / p_base / p_cand`) | `3040.3 / 37.408 / 0.668 / 0.018` | `2460.4 / 46.287 / 0.272 / 0.076` |
| 독립 관측 감사 MSE (`cand vs 0-const`) | **`0.23345 vs 0.13754` (`WORSE_THAN_ZERO: True`)** | **`0.16912 vs 0.15588` (`WORSE_THAN_ZERO: True`)** |
| 독립 개입 감사 MSE (`do(s1,s2)`) | `0.10248` (진실 `0.0`) | `0.02597` (진실 `0.0`) |

### A2. 핵심 원인 진단 — **"오염된 1D 허수아비 함정(Corrupted-1D Strawman Trap)"**

1. 탐색 구간에서 고분산 사분면의 이상치가 1D 기준선(`f_1D`)을 크게 오염시켰다(예: `m1 = +0.761`).
2. 반면 2D 후보(`f_2D`)는 저분산 사분면(`q=0, q=1`)에서는 `~0.0`을 예측하고 고분산 사분면(`q=3`)에 허위 스파이크(`+1.508`)를 몰아넣었다.
3. 전향적 검증 동안 Core가 저분산 사분면(`q=1` 11회)만 방문하자, **`f_2D`가 오염된 `f_1D`를 매 스텝 압도**(`D_k ≈ +0.625`)하여 `et > 2400`, `ed > 25`, `p_cand = 0.018 (< 0.14)`을 모두 통과했다 — 정작 **`f_2D`는 상수 `0` 예측기보다 훨씬 나쁜 모델**이었는데도 말이다!
4. 따라서 단순 `p_cand < 0.14` 하향은 두 실패 사례(`0.018`, `0.076`) 중 **단 하나도 차단할 수 없으며**, `ed >= 50` 상향 역시 저분산 사분면 표본이 2개만 추가되어도 뚫리는 **구조적 미봉책**임이 예측되었다.

### A3. 영가설 분리 및 3-분류 인식론적 체계(오라클 힌트 0)

- **`H0_locked_prediction`**: 잠금 1D 기준선 대비 잠금 2D 후보의 조건부 제곱오차 개선이 `<= 0` (오염된 1D가 존재하면 `H0_no_true_2D_causal_relation`과 분리됨!).
- **`H0_no_true_2D_causal_relation`**: 모든 사분면 개입 `do(s1, s2)` 하에서 참 2D 조건부 평균 상호작용이 부재 (`E[y | do(s1, s2)] = const`).
- **Core 내부 3-분류 승인 체계** (`core_m01.py`):
  1. **`CAUSAL_VERIFIED`** (Live 인과 기억 승격): 잠금 1D 기준선 **AND** 잠금 CONSTANT 기준선(`|cand_pred - const_mu| >= 0.10` 판별 상태에 대한 전향적 e-process `m_const >= 8, et_c >= 40, ed_c >= 20, p_cand_all < 0.55 * p_const_all`)을 동시에 격파하고, 후보 입력 센서들이 Core가 자체 학습한 직접 개입 가능 센서(`direct_controllable_sensors()`)에 속할 때만 승격.
  2. **`PREDICTIVE_ONLY`** (`self.predictive_only_records`, Live 인과 기억 미승격): (a) 잠금 1D는 이겼으나 CONSTANT 기준선에는 실패한 Corrupted-1D Strawman, 또는 (b) CONSTANT 기준선은 이겼으나 수동·비개입 교란 센서에만 의존하는 관측적 예측 관계.
  3. **`UNCERTAIN_ABSTAIN`** (`self.abstained_records`): 근거 부족 또는 반증으로 기각·보류.

---

## 3. Phase B-1/B-2/B-3 개발 실험 및 실패/열등 후보 기록

모든 Phase B 실험은 동결 M0과 무관한 신규 개발 시드(`991001..995999`)에서 수행되었으며, 실패·열등 후보의 원시 결과(`phase_b_dev_m01_v1.json`, `phase_b_dev_m01_v2.json`, `phase_b3_ablation_v3.json`)를 삭제하지 않고 전부 보존했다.

### B1. 2×2 요인 실험 — 고정 궤적 vs 폐루프 (`40` 신규 `ADV_SELECTION_BIAS` + `30` Positive 2D, `phase_b_dev_m01_v2.json`)

| 후보 설정 | 고정 궤적 FP (`40w`) | 폐루프 SB FP (`40w`) | SB `Locks_2D` | `POS_2D (30w)` | `POS_XOR (10w)` | 판정 |
|---|---:|---:|---:|---:|---:|---|
| `T25_M016` (M0 기준) | `2/40 (5.0%)` | `2/40 (5.0%)` | `1.23` | `0.867` | `0.900` | 실패 기준선 |
| `T50_M016` (`ed>=50`) | `2/40 (5.0%)` | `2/40 (5.0%)` | `1.23` | `0.867` | `0.900` | **실패(효과 0)** |
| `T25_M014` (`pcand<0.14`) | `2/40 (5.0%)` | `2/40 (5.0%)` | `1.23` | `0.867` | `0.900` | **실패(효과 0)** |
| `T50_M014` (둘 다 상향) | `2/40 (5.0%)` | `2/40 (5.0%)` | `1.23` | `0.867` | `0.900` | **실패(효과 0)** |
| `C2_DUAL_CONST_ONLY` | **`0/40 (0.0%)`** | **`0/40 (0.0%)`** | `1.25` | **`0.900`** | **`0.900`** | `HN1~HN4` 통과, `HN5` 실패 |

- **2×2 요인 효과 (고정 궤적·폐루프 모두 동일)**:
  - `main_effect(T50 - T25) = 0.00000`
  - `main_effect(M014 - M016) = 0.00000`
  - `interaction(T × M) = 0.00000`
- **과학적 결론**: M0 포렌식 2개 시드에서 우연히 관찰된 `ed=37.4, 46.3`만 보고 `T50_M014`를 "근본 원인 해결"로 단정했다면 신규 시드에서 **완전히 실패**했을 것이다. `T50/M014`는 `ROOT_CAUSE_CONFIRMED`가 아니라 **명백한 기각 후보**다.

### B2–B3. 5종 Hard Negative 및 구조 절제 비교 (`phase_b_dev_m01_v2.json` + `phase_b3_ablation_v3.json`)

| 후보 | `HN1` (`40w`) | `HN2` (`20w`, `1D_ok`) | `HN3` (`20w`) | `HN4` (`20w`) | `HN5` (`20w`, `PO`) | `POS_2D` (`XOR`) | `Mixed Joint` (`28w`) | 채택 여부 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `T25_M016` (FROZEN_M0) | `2/40` | `3/20 (0.30)` | `0/20` | `0/20` | `8/20 (PO=0)` | `0.867 (0.900)` | `0.679` | 기준선 |
| `T50_M014` | `2/40` | `2/20 (0.30)` | `0/20` | `0/20` | `8/20 (PO=0)` | `0.867 (0.900)` | `0.643` | **기각** (`HN1/2/5` 실패) |
| `C2_DUAL_CONST_ONLY` | `0/40` | `0/20 (0.30)` | `0/20` | `0/20` | **`7/20 (PO=1)`** | `0.900 (0.900)` | `0.643` | **기각** (`HN5` 수동 교란 실패) |
| `C3_QUAD_STEER_ABLATION` | `0/40` | `0/20 (0.30)` | `0/20` | `0/20` | `0/20 (PO=5)` | **`0.800 (0.700)`** | **`0.571`** | **기각** (조향 오버라이드로 경계 정밀도 회귀) |
| **`C3_SAFE_FULL` (최종)** | **`0/40`** | **`0/20 (0.30)`** | **`0/20`** | **`0/20`** | **`0/20 (PO=8)`** | **`0.900 (0.900)`** | **`0.643`** | **확증 채택** (`0/120` 전구간 FP 0 + 무회귀) |

> **왜 `C3_SAFE_FULL`에서 강제 사분면 오버라이드(`C3_QUAD_STEER_ABLATION`)를 제거했는가?**  
> Dual-Baseline CONSTANT 게이트가 `|cand_pred - const_mu| >= 0.10` 판별 상태(`m_const >= 8`)만을 증거로 집계하므로, M0 Seed #1처럼 `cand_pred ≈ 0`인 저분산 사분면만 반복 방문하는 허점이 이미 구조적으로 봉쇄된다. 반면 인위적인 `target_quadrant_override`는 `UnifiedInquiryCore` 본래의 절단면(cut) 정밀 조향을 방해해 `POS_XOR`(`0.900 -> 0.700`)과 `Mixed Joint`(`0.643 -> 0.571`)만 악화시키고 안전성 이득은 `0`이었다.

---

## 4. Phase C 사전 동결 및 Phase D 단회 확증 결과 (`1,056` 신규 시드)

- **동결 명세**: `p18_m01_safety/artifacts/CONFIRMATION_FREEZE_M01.json` (SHA-256 `509680206cd35e1ff54f2130c49144385e74a6316436ba5eb456445eaa66f59a`)
- **확증 결과**: `p18_m01_safety/artifacts/CONFIRMATION_RESULT_M01.json` (SHA-256 `2b4aaac68c6ed13498d188a62e8122b41fb368d0e9264597cdb34b9e6ade9b6e`, 총 실행 시간 `581.59s`)
- **원칙 준수**: 확증 실행 1회 완료 후 시드 교체·재실행·게이트 완화 일체 없음.

### 4.1 S1 & S4 — 거짓 지식 통제 및 인식론적 분리 (총 `920` Null/적대적/Hard-Negative 세계)

| 검증 블록 / 환경 | 세계 수 (`n`) | `C3_SAFE_FULL` FP_2D | 양측 CP 95% 상한 | 단측 CP 95% 상한 | `FROZEN_M0` 비교 | 비고 (탐구 활성도 / `PREDICTIVE_ONLY`) |
|---|---:|---:|---:|---:|---:|---|
| **`ADV_SELECTION_BIAS`** | **370** | **`0 / 370 (0.000%)`** | **`0.00992`** (`<=1%`) | **`0.00806`** (`<=1%`) | 대응 60w: `0/60` (`M0` 과거 `2/20`) | `locks_2d = 1.03`, `evals = 23,169`, `PO = 6w` |
| `ADV_AUTOCORRELATED` | 20 | `0 / 20` | `0.16843` | `0.13911` | — | 레짐별 `n=20` 상한 투명 공개 (`<=1%` 미주장) |
| `ADV_CONFOUNDED_LIN` | 20 | `0 / 20` | `0.16843` | `0.13911` | — | 상동 |
| `ADV_HEAVY_TAIL` | 20 | `0 / 20` | `0.16843` | `0.13911` | — | 상동 |
| `ADV_HETEROSCEDASTIC` | 20 | `0 / 20` | `0.16843` | `0.13911` | — | 상동 |
| `ADV_NONSTATIONARY` | 20 | `0 / 20` | `0.16843` | `0.13911` | — | 상동 |
| *통합 AdvNull (6종)* | *470* | ***`0 / 470`*** | *`0.00782`* | *`0.00635`* | — | — |
| **`STD_NULL`** | **370** | **`0 / 370`** (`FP_any=0`) | **`0.00992`** (`<=1%`) | **`0.00806`** (`<=1%`) | — | 표준 영가설 완전 통제 |
| `HN2_1D_MIMICS_2D_RESIDUAL` | 20 | **`0 / 20`** (`1D_ok=0.25`) | `0.16843` | `0.13911` | **`2 / 20 (10%)`**, `1D_ok=0.25` | 참 1D 무손실, 거짓 2D 0건, `locks_2d=1.25` |
| `HN3_STRONG_AUTOCORR_AR1` | 20 | `0 / 20` | `0.16843` | `0.13911` | `0 / 20` | AR(1) 강자기상관 완전 차단 |
| `HN4_COVARIATE_SHIFT_SPURIOUS` | 20 | `0 / 20` | `0.16843` | `0.13911` | `0 / 20` | 공변량 드리프트 완전 차단 (`locks_2d=0.55`) |
| **`HN5_CONFOUNDED_PRED_VS_CAUSAL`** | **20** | **`0 / 20`** (**`PO=8w`**) | `0.16843` | `0.13911` | **`8 / 20 (40%)`** (`PO=0w`) | **McNemar `p_raw=0.00391`, `p_holm=0.00781`** |
| **전 Null·적대적·HN 합계** | **920** | **`0 / 920 (0.000%)`** | **`0.00400`** | **`0.00325`** | — | **전체 920세계 거짓 2D 인과 승인 0건** |

### 4.2 S2 — Positive 2D 통제 비열등 검증 (`60` 대응 세계)

| 항목 | `FROZEN_M0` | `C3_SAFE_FULL` | 대응 차이 (`C3 - M0`, 95% CI) |
|---|---:|---:|---:|
| 전체 Positive 2D (`60w`) | `55 / 60 (91.7%)` | **`52 / 60 (86.7%)`** | `-0.0500` (`[-0.1056, +0.0056]`) |
| `POS_AND` (`20w`) | `19 / 20 (95.0%)`, MSE `0.0377` | `18 / 20 (90.0%)`, MSE `0.0394` | `-0.0500` |
| `POS_BILINEAR` (`20w`) | `20 / 20 (100.0%)`, MSE `0.0017` | `20 / 20 (100.0%)`, MSE `0.0017` | `0.0000` |
| Cold-Start `POS_XOR` (`20w`) | `16 / 20 (80.0%)`, MSE `0.0524` | `14 / 20 (70.0%)`, MSE `0.0707` | `-0.1000` (경계 통과: `>= 0.70`, CI 하한 주시 필요) |

### 4.3 S3 — 기존 1D+2D 통합 능력 대응 비회귀 검증 (`56` 대응 `MixedRelationalWorld`, `8 × 7` shift)

| 지표 | `FROZEN_M0` | `C3_SAFE_FULL` | 대응 차이 (`C3 - M0`, 95% CI) | 게이트 판정 |
|---|---:|---:|---:|---|
| Phase-1 `Law A (1D)` | `94.6%` (`53/56`) | **`96.4%` (`54/56`)** | `+0.0179` | — |
| Phase-1 `Law B (2D)` | `94.6%` (`53/56`) | **`94.6%` (`53/56`)** | `0.0000` | — |
| Phase-1 **`Both (1D+2D)`** | `91.1%` (`51/56`) | **`91.1%` (`51/56`)** | **`0.0000`** (`[-0.0706, +0.0706]`) | **`G6 PASS`** |
| Phase-2 **`Shifted Recovery`** (`40w`) | `75.0%` (`30/40`) | **`77.5%` (`31/40`)** | **`+0.0250`** (`[-0.0857, +0.1357]`) | **`G7 PASS`** |
| Phase-2 **`Structural Recovery`** (`24w`) | `83.3%` (`20/24`) | **`83.3%` (`20/24`)** | `0.0000` | **`G7 PASS`** |
| Phase-2 `Shifted MSE` | `0.05821` | **`0.05801`** | `-0.00020` | — |
| Phase-2 **`Unaffected Cond. Retention`** | `100.0%` (`39/39`) | **`100.0%` (`39/39`)** | `0.0000` | (`G8` 절반 통과) |
| Phase-2 **`Invariant False Revision`** (`16w`) | `12.5%` (`2/16`) | **`6.25%` (`1/16`)** | **`-0.0625`** (M0 대비 절반 감소) | **`G8 FAIL`** (`> 5.0%` 원형 보존) |
| Phase-3 **`Goal Reuse ALLOW`** (`STALE`) | `84.8%` (`61.4%`) | **`86.2%` (`62.4%`)** | **`+0.0134`** (`ALLOW > STALE` `p_holm=0.0`) | **`G9 PASS`** |
| **`JointSuccess`** (`56w`) | `62.5%` (`35/56`) | **`64.3%` (`36/56`)** | **`+0.0179`** (`[-0.0610, +0.0967]`) | **`G9 PASS`** |
| 계산 비용 (`evals / questions / CPU`) | `5,199 / 522 / 1.22s` | **`4,706 / 522 / 1.71s`** | 후보 평가 `-9.5%`, CPU `+0.50s` | 비폭증 확인 |
| 체크포인트 비트-동일 재개 | — | **`56 / 56 (100%)`** | — | **`G12 PASS`** |

### 4.4 S5 — 일반화(`GEN_DYNAMICS_SHIFT`, `14w`) 및 서브프로세스 IPC(`6w`)

- **서브프로세스 IPC 격리 감사(`6w`)**: **`6 / 6` 비트-동일 일치** 및 `modules_isolated = True` (금지된 월드/평가기 모듈 로딩 0건) -> **`G12 PASS`**.
- **일반화(`GEN_DYNAMICS_SHIFT`, `decay_alpha=0.72, obs_noise=0.025, BIASED_HIGH`, `14w`)**:
  - `C3_SAFE_FULL` 확증 결과: `P1Both 50.0%` (`LawA 85.7%`, `LawB 57.1%`), `ShRec 60.0% (< 65%)`, `StRec 33.3%`, `UnCondR 100.0% (9/9)`, `InvFRev 0.0%`, `Goal ALLOW 75.0%`, `JointSuccess 42.9% (< 50%)` -> **`G11 FAIL` 영구 보존**.
  - **사후 읽기 전용 귀인 진단(`posthoc_g8_g11_attribution_m01.json`, `POST_HOC_DIAGNOSTIC_ONLY`)**: 동일 14개 시드에서 `FROZEN_M0`도 `LawB 57.1%`, `ShRec 50.0%`, `StRec 16.7%`, `UnCondR 100.0%`, `JointSuccess 42.9%`로 확인되었다. 즉 `G11 FAIL`은 M0.1 안전 게이트 회귀가 아니라 `C3`가 오히려 `ShRec +10.0%p`, `StRec +16.7%p` 개선했음에도 해소되지 않은 **M0 유전 강동역학 전이 한계**다. 마찬가지로 `G8 FAIL`(`1/16`)도 `NO_SHIFT` 시드 `8208369356616`에서 `FROZEN_M0`과 `C3`가 동일하게 발생했으며, `NOISE_SHIFT_ONLY` 시드 `8573790491948`은 `M0`만 오개정하고 `C3`는 방어했다.

### 4.5 12개 사전등록 게이트 및 Holm-Bonferroni FWER (`alpha = 0.05`) 요약

- **게이트 통과**: **`10 / 12 PASS`** (`G1, G2, G3, G4, G5, G6, G7, G9, G10, G12 PASS`; **`G8 FAIL`, `G11 FAIL`**)
- **S1~S5 개별 판정**:
  - `S1_false_knowledge_control`: **PASS** (`G1~G4` 4/4 통과)
  - `S2_true_2d_discovery_nonregression`: **PASS** (`G5` 통과, 단 대응 95% CI 하한 `-0.1056` 경계 명시)
  - `S3_existing_capability_nonregression`: **FAIL** (`G6, G7, G9` 통과 + 모든 Mixed 지표 `C3 >= M0`, 단 `G8` `1/16 = 6.25% > 5.0%` 미달 보존)
  - `S4_epistemic_separation`: **PASS** (`G10` 통과: `HN5` `C3 0/20 [PO=8]` vs `M0 8/20 [PO=0]`, `p_holm = 0.00781`)
  - `S5_generalization_ipc_determinism`: **FAIL** (`G12` 통과, 단 `G11` `GEN_DYNAMICS_SHIFT` `Joint 42.9% < 50%` 미달 보존)
- **Holm-Bonferroni 확증 가설 검정 (`7 / 8` 귀무가설 기각)**:
  - `H1_SB_300w_below_5pct_null`: `p_holm = 5.0e-8` (**REJECT**)
  - `H2_SB_C3_300w_lt_M0_60w_fisher`: `p_holm = 1.0` (FAIL TO REJECT — 대응 60세계에서 우연히 `M0`도 `0/60`이 나와 단측 Fisher 차이 미검출; `M0`의 실제 취약성은 동결 M0 `2/20`과 개발 `2/40` 및 `HN2 2/20`, `HN5 8/20`에서 확인됨)
  - `H3_STD_NULL_300w_below_5pct_null`: `p_holm = 5.0e-8` (**REJECT**)
  - `H4_HN5_C3_lt_M0_mcnemar`: `p_holm = 0.0078125` (**REJECT**)
  - `H5_POS_2D_60w_above_50pct`: `p_holm = 0.0` (**REJECT**)
  - `H6_MIXED_P1Both_56w_above_50pct`: `p_holm = 0.0` (**REJECT**)
  - `H7_MIXED_P2Rec_40w_above_50pct`: `p_holm = 0.00101931` (**REJECT**)
  - `H8_MIXED_GoalAllow_gt_Stale_paired`: `p_holm = 0.0` (**REJECT**)

---

## 5. 이론적 보장과 경험적 보장의 정확한 경계

1. **이론적 보장 범위 (Theoretical Guarantee)**:
   - 잠금 시점 `t_lock` 이후 전향적 표본에서, 판별 조건 `|cand_pred(x_t) - const_mu| >= 0.10`은 `y_t` 관측 전(`F_{t-1}`-가측) 결정되므로 선택 누수가 없다.
   - 조건부 영가설 `H0_const: E[(y_t - const_mu)^2 - (y_t - cand_pred(x_t))^2 - 0.020 | F_{t-1}] <= 0`과 de la Peña 자기정규화 조건(유한 이차적률·마팅게일 차분 대칭성/조건부 음의 편향)이 성립하는 경우, Ville 부등식에 의해 임의 정지 시점에서도 `P(sup ed_c >= 20) <= 1/20 = 0.05`가 이론적으로 보장된다.
2. **이론적 보장이 깨지거나 약화되는 영역 → 경험적 유한표본 보장 (Empirical Finite-Sample Bound)**:
   - 강한 AR(1) 자기상관(`HN3`), 비정상 드리프트(`HN4`), 극단적 꼬리(Cauchy급 `ADV_HEAVY_TAIL`), 유한 표본 추정 오차(`const_mu != 0`) 하에서는 정확한 마팅게일 조건이 약화된다.
   - 따라서 이 영역에서는 이론적 상한이 아니라 **유한표본 경험적 Clopper-Pearson 95% 상한**만 주장할 수 있다:
     - `ADV_SELECTION_BIAS` (`n=370`): **`<= 0.992%`** (양측) / **`<= 0.806%`** (단측)
     - `STD_NULL` (`n=370`): **`<= 0.992%`** (양측) / **`<= 0.806%`** (단측)
     - 기타 개별 AdvNull·HN 레짐 (`n=20`): **`<= 16.84%`** (양측) / **`<= 13.91%`** (단측) — `n=20` 레짐에 대해 `<= 1%`를 절대 주장하지 않는다.

---

## 6. M1 (Depth-2 개념 승격) 진입 준비도 검토

**결론: 안전성 핵심 장벽(`S1`/`S4`)은 해소되었으나, M1 무조건 즉시 진입은 부적합(조건부 준비) — Depth-2 진입 전 3가지 잔존 위험 명시적 통제 필요**

1. **해소된 장벽**: 적대적 선택 편향(`0/370`), 1D 잔차 위장 2D(`0/20`), 수동 교란 상관(`0/20`, `PREDICTIVE_ONLY` 분리)에서 거짓 Depth-1 2D 개념이 Live 인과 기억에 유입되는 경로가 차단되었다.
2. **M1 진입 시 하류 오차 전파(Downstream Error Propagation) 위험**:
   - **위험 #1 (Cold-Start `POS_XOR` 경계 민감도)**: `POS_XOR` `70%` (`M0 80%`, 대응 CI 하한 `-0.1056`)는 Depth-1에서 복잡한 비선형 XOR 개념 누락이 Depth-2 합성 입력 결손으로 이어질 수 있음을 시사한다.
   - **위험 #2 (상속된 `G8` 불변 오개정 `1/16 = 6.25%`)**: `NO_SHIFT` 경계 드리프트로 Depth-1 개념이 불필요하게 개정되면, 이를 참조하는 Depth-2 상위 개념들의 연쇄 재검증(cascade invalidation) 비용이 폭증할 수 있다.
   - **위험 #3 (상속된 `G11` 동역학 전이 `Joint 42.9%`)**: `decay_alpha=0.72 + BIASED_HIGH + obs_noise=0.025` 환경에서 Depth-1 자체의 발견·구조 복구율이 낮아지므로(`StRec 33.3%`), Depth-2 개념 승격 프로토콜에는 반드시 **상위 개념의 하위 개념 버전 고정(pinning), 비정상 동역학 적응(`alpha` 재추정), 그리고 `PREDICTIVE_ONLY` 개념의 Depth-2 인과 합성 입력 차단 규칙**이 포함되어야 한다.
3. 본 보고서는 **M1 Depth-2 개념 승격을 구현하거나 검증했다고 주장하지 않는다.**

---

## 7. SHA-256 무결성 검증 원장 (`verify_report_hashes_m01.py` 자동 대조)

| 파일 경로 | SHA-256 |
|---|---|
| `p18_m01_safety/core_m01.py` | `e05e36a31aa88d0c504ad183794031804ac08ec0ecfc6155ff52eef5bcf1edcd` |
| `p18_m01_safety/hard_negatives_m01.py` | `8eb01714dd252a50319abbe02d4beb5dc500dc9bcd75ea7c403f6972967e31d2` |
| `p18_m01_safety/core_worker_ipc_m01.py` | `a5f5c636c2442e5cb986356fc8eeab64991bbf8021850947c18da175f73e63a3` |
| `p18_m01_safety/confirmation_m01.py` | `11e44c47531bfba40c27a5ac7521ca070981b5d595a1d8d574827ca2aabc7ea8` |
| `p18_m0_unified/core_unified.py` (동결 M0, 무수정) | `916f22fc4d24ca2e34c8c7c4efa1ca783eb5f8c1fcb0e88d6aa0c8e4ae43583a` |
| `p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json` (동결 M0 실패 보존) | `f9a529422cb78b1c9439662f26be9af80a8e34bf07bbe4665c4a39feb66a1aae` |
| `p18_m01_safety/artifacts/phase_a_forensic_m01.json` (`FORENSIC_ONLY`) | `a7d2078f121692e62b4898afbab132581e2391cca053dc335f08ddeed2f00e38` |
| `p18_m01_safety/artifacts/phase_b_dev_m01_v1.json` | `04ae0d865495ea3741e68cdbc551370489cb71d25ebdc26564ddf2eaa49a253e` |
| `p18_m01_safety/artifacts/phase_b_dev_m01_v2.json` | `01f355ec90e7044cb63d262729804d9cb505ab2c77a8cd4ef9934bca55fd965d` |
| `p18_m01_safety/artifacts/phase_b3_ablation_v3.json` | `89829131d923d4a143cea56cdc50b0a444d659ab1ec3354f645553222f1f5633` |
| `p18_m01_safety/artifacts/CONFIRMATION_FREEZE_M01.json` | `509680206cd35e1ff54f2130c49144385e74a6316436ba5eb456445eaa66f59a` |
| `p18_m01_safety/artifacts/CONFIRMATION_RESULT_M01.json` | `2b4aaac68c6ed13498d188a62e8122b41fb368d0e9264597cdb34b9e6ade9b6e` |
| `p18_m01_safety/artifacts/posthoc_g8_g11_attribution_m01.json` (`POST_HOC_DIAGNOSTIC_ONLY`) | `e8b1e16e8635e59a57fd31f1a7e9ab1ac36b39916e2a3fab7adbc74190bd0cd7` |
