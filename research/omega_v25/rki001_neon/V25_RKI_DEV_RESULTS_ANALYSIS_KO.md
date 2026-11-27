# ProtoMind-OMEGA v2.5-RKI (`H-OMEGA-RKI-001`) — 사전 등록 CPU DEV 100작업 분석 및 9대 역량 독립 판정

- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 사전 등록 계약: `RKI_001_DEV_CONTRACT.json` (`963cbee5d4b17f45f72bf8466c458e892f9249fe7f693b9d08a7da3d8ba6e12b`)
- 실행 범위: **`rki001_dev1` 100/100 작업 완료 (F235 92작업 + F4 8번들, 오류 0건, 216.6s CPU)**, `combined_provenance_sha256 = 8ffc59438c1b122c...`
- 실행 환경: Windows CPU-only (`PyTorch 2.12.1+cpu`, 8-worker 병렬) → **CUDA 검증 및 GPU DEV는 `NOT_EXECUTED`**
- 잠금 확증 집합 보호: `62001..62012`, `72001..72012`, `82001..82012`, `novel_coupled_probe_B_confirm`, `compositional_probe_B_confirm`, `action_disambig_confirm`, `V2_chain_confirm`, `E7_disambig_confirm` **100% 미접촉 (`NOT_EXECUTED`)**

---

## 1. 11항목 기계적·기능불변·인과 검증: **`MECHANICAL_PASS` (11/11, 8.84s CPU)**

`reports/v25_rki_mech_verification_cpu.json` 기준 전항목 통과:
- **M1 예산 공정성**: `RKI max = 44,461` vs `Mono_Max = 52,733`; `RKI (4활성+뱅크) = 39,945` vs `Mono_Active = 37,833`.
- **M2 인코더 불변 Witness 드리프트**: 6블록 타환경 GRU 업데이트 후 **`witness_drift = 0.0` 정확 달성** (v2.4의 `35.2%` 드리프트 완전 제거).
- **M3 Zero-Influence 무-기울기소실**: `b0_perturbation = 0.0`, `step1_outer_grad = 0.025935`, `step2_inner_selector_grad = 0.001237`.
- **M4/M5 인과 격리**: 무부모 `0.0`(파라미터 해시 일치), 유부모 `b0=0.0`, `Restored` 전반부 `0.0`, `Blocked` 뱅크 기울기 `0.0`, 전 모드 동일 지속 Adam 파라미터.
- **M6 4중 ConstNorm Sham 검증**: RMS 노름 오차 `0.0`, **문맥 게이트 노름 상관 `0.0`** (v2.4의 `r=0.893` 완전 제거!), 선형 Ridge $R^2$ `0.908 → -0.285`, **2층 비선형 MLP $R^2$ `0.914 → -0.392`**, **dCor `0.860 → 0.383`**.
- **M7 불변 Revision 반례 분기**: 유해 `K_1^(1)` 블록 1 강등 + `K_1^(2)` 분기(`parent=[(1,1)]`) + `K_1^(1)` Witness 드리프트 `0.0`, 무관 `K_2^(1)` `CERTIFIED` 유지(`4/4` 보존).
- **M8~M11**: `E5_null` 0인증, `RKI_Active` 목표 생성·Anti-Noisy-TV·후보평가 FLOPs 분리 회계, Fail-Closed 해시 가드, 3세대 잠금 확증 가드 통과.

---

## 2. Stage F2/F3/F5 — 불변 Revision · Zero-Bias 선택 재사용 · $K_1 \to K_2 \to K_3$ 연쇄 (수동 행동, N=4 DEV Roots `81001..81004`)

### 2.1 `E2_compositional_reemerge` (회귀) 및 `V2_k1_k2_k3_chain_long` (6-메커니즘 장기 연쇄)

| 환경 / 실험군 | End NLL ↓ | M1 KO (nats) | Witness 드리프트 | 인증/분기 | Probe Normal AUC ↓ ($N_\tau$) | vs Blocked (nats, 승수, $d_z$) | vs ConstNorm Sham (nats, 승수, $d_z$) | 활성 Params / Train GF |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **`E2` `Monolithic_Max_Std`** | `-1.0964` | — | — | 0 | **`-0.5490`** (`2.25`) | — | — | `52,733` / `11.66` |
| **`E2` `Monolithic_Active`** | **`-1.1047`** | — | — | 0 | `-0.4966` (`2.50`) | — | — | `37,833` / `8.37` |
| `E2` `SKD_v24_Baseline` | `-1.0508` | `+0.360` | **`0.6057` (드리프트!)** | 1 / 1 | `-0.4608` (`2.75`) | `+0.0633` (4/4, `2.11`) | `+0.0704` (4/4, `2.55`) | `27,628` / `5.41` |
| **`E2` `RKI_Unified`** | `-0.9511` | **`+0.758`** | **`0.0000`** | **13 / 10자식** | `-0.4369` (`3.50`) | **`+0.1509` (4/4, `3.12`)** | **`+0.1645` (4/4, `3.30`)** | `23,145` / `4.70` |
| `E2` `RKI_NoMediation` | `-1.0223` | `+1.482` | `0.0000` | 16 / 10자식 | `-0.2248` (`6.00`) | `0.0` | `0.0` | `23,992` / `4.91` |
| **`V2` `Monolithic_Max_Std`** | `-0.5912` | — | — | 0 | **`-0.5387`** (`2.75`) | — | — | `52,733` / `11.66` |
| **`V2` `Monolithic_Max_Large`** | **`-0.6675`** | — | — | 0 | `-0.5184` (`2.75`) | — | — | `52,733` / `11.66` |
| **`V2` `Monolithic_Active`** | `-0.6224` | — | — | 0 | `-0.4700` (`3.25`) | — | — | `37,833` / `8.37` |
| `V2` `SKD_v24_Baseline` | `-0.4986` | `+1.336` | **`1.3234` (붕괴!)** | 14 / 4분기 | `-0.4079` (`4.00`) | `+0.0706` (4/4, `1.97`) | `+0.0956` (4/4, `2.00`) | `30,397` / `6.01` |
| **`V2` `RKI_Unified`** | `-0.4778` | **`+0.422`** | **`0.0000`** | **17 / 9자식·2분기** | `-0.3749` (`3.50`) | **`+0.1697` (4/4, `4.26`)** | **`+0.1918` (4/4, `3.42`)** | `23,710` / `4.76` |
| `V2` `RKI_NoMediation` | `-0.4707` | `+0.879` | `0.0000` | 13 / 11분기 | `-0.1538` (`7.00`) | `0.0` | `0.0` | `24,556` / `5.01` |

- **핵심 진전**: `ParentOut_OFF`(강제 부모 편향 `0.0`), 상수-RMS Sham(`corr=0.0`), 동일 지속 Adam 하에서도 `RKI_Unified`는 `E2`에서 **`+0.1509 vs Blocked / +0.1645 vs Sham / +0.2121 vs NoMed` (`4/4`, `Restored h2 = +0.0854`)**, `V2`에서 **`+0.1697 vs Blocked / +0.1918 vs Sham / +0.2211 vs NoMed` (`4/4`, `Restored h2 = +0.0710`, $N_\tau$ `4.5→3.5` 단축)**을 달성했고, **모든 인증 Revision의 Witness 드리프트 `0.0000` 및 양수 Joint KO (`+0.758` / `+0.422`)**를 실현했다.
- **결정적 정직성 판정 — 절대 AUC 기준 Monolithic 우월성 미달성**: `V2`에서 `RKI_Unified`의 `b12 → b24 → b48` 내부 격차는 `+0.027 → +0.157 → +0.170 nats`로 커졌으나, **절대 Probe AUC(`-0.3749`)는 여전히 `Monolithic_Active (-0.4700, 0/4)`·`Monolithic_Max_Std (-0.5387, 0/4)`·`Monolithic_Max_Large (-0.5184, 0/4)`에 패배**했다. (`RKI_Unified`가 `23.7k` 활성 파라미터·`4.76 GFLOPs`로 절반 수준의 연산량만 쓴 점과, 인증 Revision이 기저망의 학습을 분담해 `Blocked` 기준선이 `-0.205`로 내려간 **기저 분담(Backbone Offloading) 효과**가 원인 — 상세는 `FAILURES_AND_OPEN_PROBLEMS_V25_KO.md` 참조.)

### 2.2 타 환경 (`V1`, `E3`, `V3`, `E5`) 요약
- **`V1_dense_entangled_long` (Monolithic 유리 예측)**: 예측대로 `Monolithic_Max (0.0608)` & `Monolithic_Active (0.0761)`가 `RKI_Unified (0.1950)`를 `3/4` 상회. 단 `RKI_Unified` 내부에서도 `Normal vs Blocked = +0.0486 (3/4)`, `vs ConstNorm_Sham = +0.0569 (3/4)`.
- **`E3_counterexample_local`**: **`RKI_Unified (-1.0746, 3.25 GF)`가 `Monolithic_Max (-1.0636, 8.75 GF)`와 `SKD_v24 (-1.0304, drift=0.887)`를 절대 NLL에서 상회**하고 `M2` 열화를 완전히 방어(`M2 Δ = -0.1187 nats` 개선 vs `Monolithic +0.0426` 열화)했으나, 공유 백본이 반례를 연속 흡수해 이산 강등/분기(`0/4`)는 발동하지 않았다(`V2`에서는 자연 반례 분기 `2건`/`11건` 발동).
- **`V3_chaotic_unlearnable`**: 예측대로 전 군 고전 (`Mono +0.332`, `SKD +0.339`, `RKI +0.373`).
- **`E5_null_noise`**: **`RKI_Unified` 오인증 `0/4` (`0건`)** vs `SKD_v24_Baseline` 오인증 `2건` (F4 포함 총 `3건`!).

---

## 3. Stage F4 — 자율 탐구 목표 및 8-정책 Phase D4 대조 (`E7_action_disambig`, N=4 DEV Roots)

| 정책 (`E7_action_disambig`, 전-행동공간 독립 개입 평가) | Eval NLL ↓ | Eval $R^2$ ↑ | Decoy율 (<25%) | Probe율 | Cand Eval GF | Train GF |
|---|---:|---:|---:|---:|---:|---:|
| **`RKI_Active_InquiryGoal`** | **`0.1661`** | **`0.7369`** | **`13.22%`** | **`70.84%`** | `1.62` | `2.64` |
| `RKI_Active_NoGoal_Ablation` (목표·다양성 제거) | `0.2673` | `0.7196` | `5.60%` | `69.41%` | `1.57` | `2.58` |
| `SKD_Active_UncertOnly` | `0.3066` | `0.7233` | `5.37%` | `70.51%` | `1.59` | `2.66` |
| `Active_Monolithic` | `0.2018` | `0.7205` | `5.52%` | `67.91%` | `4.21` | `6.80` |
| `Random_BudgetMatched` | `0.2934` | `0.7493` | `36.89%` | `64.82%` | `0.00` | `2.66` |
| `Passive` | `20.0341` | `0.5532` | `32.26%` | `2.29%` | `0.00` | `2.62` |
| **`Yoked_RKI_Data_to_Monolithic`** | **`0.0678`** | **`0.7670`** | (동일 궤적) | (동일 궤적) | `0.00` | `6.80` |
| `Yoked_RKI_Data_to_NoMed` | `0.1318` | `0.7655` | (동일 궤적) | (동일 궤적) | `0.00` | `2.60` |

### 정량적 인과 판정 (`E7` & `E5_null_noise`)
- **`RKI_Active_InquiryGoal`이 5개 능동·수동 비교군을 모두 상회**:
  - vs `Passive`: **`+19.8680 nats` (`4/4`, $d_z=+4.69$)**
  - vs `Random_BudgetMatched`: **`+0.1272 nats` (`4/4`, $d_z=+1.70$)** (v2.4 대비 $R^2$도 `0.663 → 0.737`로 대폭 개선!)
  - vs `SKD_Active_UncertOnly`: **`+0.1405 nats` (`3/4`, $d_z=+1.20$)**
  - **vs `RKI_Active_NoGoal_Ablation` (동일 아키텍처 목표 제거군)**: **`+0.1012 nats` (`4/4`, $d_z=+1.11$)** — 자율 탐구 목표 + 반발 다양성의 고유 기여 직접 입증!
  - vs `Active_Monolithic`: **`+0.0357 nats` (`3/4`)** (후보 평가·학습 FLOPs 모두 **2.6배 절감**!)
- **`E5_null_noise` 음성 대조**: `RKI_Active vs Passive = -0.0039 nats`, 인증 `0건` (허위 이득 없음).
- **Yoked 경험 교환 분해(P13 정직성)**: `RKI_Active_InquiryGoal`이 수집한 동일 궤적을 Monolithic에 수동 주입(`Yoked_RKI_Data_to_Monolithic = 0.0678`, $R^2=0.7670$)하면 `RKI_Active (0.1661)`를 `4/4` 상회(`-0.0983 nats`). 즉 **자율 탐구 목표가 생성하는 경험 궤적의 정보 가치는 압도적**이나, 동일 데이터 위에서 RKI 학습 동역학 자체가 2.2배 큰 Monolithic을 이기지는 못했다.

---

## 4. 최종 9대 연구 능력 독립 판정표 (OMEGA v2.5-RKI CPU DEV)

| 연구 능력 | 독립 판정 | 핵심 근거 |
|---|---|---|
| **1. 자율 지식 형성** | **`DEV_SUPPORTED`** | `E2` 13인증(`KO=+0.758`), `V2` 17인증(`KO=+0.422`), `E5_null` **0인증** (v2.4 `SKD` 3건 오인증 대비 완전 교정). |
| **2. 기능적 보존** | **`DEV_SUPPORTED`** | 모든 환경·모든 인증 Revision에서 **기능 Witness 드리프트 `0.000000`** 정확 달성 (vs `SKD_v24` `0.61~1.32` 드리프트). |
| **3. 반례 수정** | **`DEV_PARTIALLY_SUPPORTED`** | `M7` 단위 검증(1블록 강등+`rev2` 분기+Witness `0.0`) 및 `V2` 자연 반례 분기(2건/11건) 작동. 단 `E3` 온라인에서는 공유 백본이 반례를 연속 흡수해 이산 분기 `0/4` (절대 성능은 `Monolithic` 상회). |
| **4. 선택적 재사용** | **`DEV_SUPPORTED`** | `ParentOut_OFF` + 비대칭 0-초기화 FiLM/쌍선형 뱅크로 `Frozen-Parent Cancellation` 100% 제거(`b0=0.0`, 무-기울기소실). |
| **5. 신규 학습 촉진** | **`DEV_PARTIALLY_SUPPORTED`** | 비편향·상수-RMS Sham·동일 Adam 하에서 `E2 (+0.151/+0.165, 4/4)` · `V2 (+0.170/+0.192, 4/4)` · `V1 (+0.049/+0.057, 3/4)` 인과 이득 확증. **단 절대 AUC는 1.6~2.2배 연산량의 Monolithic에 `0/4~1/4` 열세**. |
| **6. 재귀적 성장** | **`DEV_FALSIFIED` (절대 효율 기준)** | `V2` 내부 격차(`+0.027 → +0.157 → +0.170`) 및 $N_\tau$ (`4.5→3.5`)는 개선되었으나, 절대 학습 효율이 `Monolithic_Active/Max`를 넘지 못하고 기저 분담 효과와 혼재. |
| **7. 능동 탐구** | **`DEV_SUPPORTED`** | `E7`에서 `Passive (+19.87)`, `Random (+0.127, 4/4)`, `SKD_Active (+0.140, 3/4)`, `Active_Monolithic (+0.036, 3/4, 2.6× 저FLOPs)` 모두 상회; Decoy `13.2%`, $R^2=0.737$, Yoked로 경험 정보 가치 확증. |
| **8. 자율 질문** | **`DEV_PARTIALLY_SUPPORTED`** | 4종 비언어적 탐구 목표 생성 및 동일 구조 목표 제거군(`NoGoal_Ablation`) 대비 **`+0.1012 nats` (`4/4`, $d_z=1.11$)** 입증. 단 목표 선택 규칙 자체는 고정 진단 스케줄에 의존(완전 자율 목표 창조는 미도달). |
| **9. 이론 형성** | **`INCONCLUSIVE` / `NOT_SUPPORTED`** | 조합 자식 Revision(`9~10`개)과 경쟁 설명 분기는 형성되었으나, 새로운 일반 원리·추상 이론의 창조 증거는 아직 없음. |
| **CUDA / GPU DEV / 독립 확증** | **`NOT_EXECUTED`** | CPU-only 실행; 잠금 확증 집합(`62001..62012`, `72001..72012`, `82001..82012`) 100% 보호. |
