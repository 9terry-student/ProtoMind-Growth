# ProtoMind-OMEGA v2.4 (`H-OMEGA-SKD-001`) — 사전 등록 CPU DEV 결과 분석 및 7대 역량 독립 판정

- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 사전 등록 계약: `SKD_001_DEV_CONTRACT.json` (SHA-256 `4c4da5318ad736cd6d3b41427f61935e9805ee15b01d3cd77002abb5933b6db3`)
- 실행 환경: Windows CPU-only (`PyTorch 2.12.1+cpu`, 8-worker 병렬, **CUDA / GPU DEV 미실행 `NOT_EXECUTED`**)
- 잠금 확증 집합 보호: `62001..62012`, `72001..72012`, `novel_coupled_probe_B_confirm`, `compositional_probe_B_confirm`, `action_disambig_confirm` **100% 미접촉 (`NOT_EXECUTED`)**
- 실험 계보 분리 (Fail-Closed SHA-256 바인딩, 무검증 재사용 0건):
  - **`skd001_dev1` (92/92 완료, 168.7s, `combined_sha = a343876e...`)**: 초기 절대 잔차 임계값(`0.08`) + 탐욕 `argmax` 능동 탐구 기준선. 규모-의존 임계값 때문에 `E1`/`E2`/`E3`/`E6`에서 단위가 0개 분화되었고, `E7`에서 탐욕 모서리 붕괴(`Active 0.4098` vs `Random 0.2705`)를 드러냄. 원시 결과 전량 무수정 보존.
  - **`skd001_dev2` (92/92 완료, 181.8s, `combined_sha = 45e1c801...`)**: 무차원 정규화 잔차 트리거(`sq_err/pred_var >= 1.05`, `hetero_ratio >= 2.0`) + Boltzmann 다양성 능동 탐구로 보정 후 별도 ID로 전량 신규 실행.

---

## 1. 10항목 기계적·인과 불변량 검증: **`MECHANICAL_PASS` (10/10, 8.92s CPU)**

`reports/v24_skd_mech_verification_cpu.json` 기준 전항목 통과:
- **V1 공정 자원 예산**: `SKD_Unified max = 40,992` vs `Monolithic_MaxMatched = 41,521` (1.013×); `SKD (3활성+어댑터) = 33,717` vs `Monolithic_ActiveMatched = 32,579` (0.966×).
- **V2 Shadow HOLD 무절단 충격**: 회수 충격 **`0.0`**.
- **V3 무부모 완전 No-Op**: `Normal vs Blocked = 0.0`, `Normal vs Sham = 0.0`, 파라미터 해시 **완전 일치 (`True`)**.
- **V4 유부모 인과 격리**: `b0_diff_blocked = 0.0`, `b0_diff_sham = 0.0`, `Restored vs Blocked` 전반부 최대 차이 `0.0`, `Blocked` 하 Prior Bus 기울기 `0.0`.
- **V5 비선형 Sham 정보 파괴**: 노름 오차 `2.38e-7`, 선형 Ridge $R^2$ `0.9619 → -0.2693`, **2층 비선형 MLP $R^2$ `0.9468 → -0.3030`**, **거리상관(dCor) `0.7520 → 0.3068`**.
- **V6 문맥 보존 vs 국소 반례 강등**: 문맥 내부 유해 단위 **블록 1 강등**, 문맥 외부 단위 **`CERTIFIED` 유지 (`4/4` 비활성 보존)**.
- **V7 Null 잡음 0 인증**: `E5_null_noise` 10블록 인증 `0`, 임시 `0`, 대기 `0`.
- **V8 능동 탐구 Anti-Noisy-TV**: `decoy_rate = 1.04%`, `probe_rate = 69.79%`, Yoked SHA-256 일치.
- **V9 Fail-Closed 해시 거부** 및 **V10 잠금 확증 가드**: 모두 통과.

---

## 2. Stage S1 — 아키텍처 분화 및 인과적 지식 매개 (수동 외생 행동 고정, `skd001_dev2`, N=4 DEV Roots)

### 2.1 `E2_compositional_reemerge` (SKD 유리 예측: 3단계 다중 메커니즘 + M1 재등장 + 미경험 조합 Probe A)

| 실험군 | End NLL ↓ | M1 재등장 NLL ↓ | Probe Normal AUC ↓ | Probe Blocked | Probe Sham | Normal vs Blocked Δ (nats, 승수, $d_z$) | Normal vs Sham Δ (nats, 승수, $d_z$) | 활성/인증 단위 | 활성 Params / Train GFLOPs |
|---|---:|---:|---:|---:|---:|---|---|---:|---|
| **`Monolithic_ActiveMatched`** | `-0.9822` | **`-1.2417`** | **`-0.4653`** | — | — | — | — | 0 / 0 | `32,579` / `7.21` |
| **`Monolithic_MaxMatched`** | **`-1.0462`** | `-1.1256` | `-0.4557` | — | — | — | — | 0 / 0 | `41,521` / `9.18` |
| `Legacy_RPC_Additive` | `-0.8575` | `-0.8281` | `-0.4216` | `-0.3196` | `-0.2977` | `+0.1020` (4/4, `1.51`) | `+0.1239` (4/4, `1.79`) | 17 / 1 | `23,514` / `4.70` |
| **`SKD_Unified`** | `-0.9173` | `-0.9427` | `-0.3831` | `-0.2609` | `-0.2407` | **`+0.1222` (4/4, `2.78`)** | **`+0.1424` (4/4, `3.76`)** | **21 / 1** | `29,024` / `5.33` |
| `SKD_NoMediation` | `-0.9013` | `-0.9109` | `-0.3733` | `-0.3733` | `-0.3733` | `0.0` | `0.0` | 20 / 1 | `28,418` / `5.35` |

- **문맥 보존(Phase A2)**: `SKD_Unified`는 Stage 2(M1 비활성 구간)에서 **문맥 외 오강등 `0건`**, 누적 비활성 보존 블록 **`434`단위-블록**을 달성(`Legacy_RPC_Additive`는 보존 `0`, 오강등 `1`).
- **단계별 프로브 누적 성장 (`b16 → b32 → b48`)**: `SKD_Unified`의 `Normal vs Blocked` 격차는 `+0.0448 (4/4) → +0.0364 (4/4) → +0.1222 (4/4)`, `Normal vs Sham`은 `+0.0544 (3/4) → +0.0537 (4/4) → +0.1424 (4/4)`로 4/4 root에서 `b48 > b16` 성장(`+0.0774` / `+0.0881` nats) 및 `Restored` 후반부 회복 `+0.0512 nats`를 보였다.
- **그러나 결정적 정직성 반증 — 동결 부모 상쇄 교란(Frozen-Parent Cancellation Confound) 발견!**:
  - `SKD_Unified`는 `E2_comp_probe_A` 절대 성능(`-0.3831`)에서 **`Monolithic_ActiveMatched (-0.4653, 0/4)`**, **`Monolithic_MaxMatched (-0.4557, 0/4)`**, **`Legacy_RPC_Additive (-0.4216, 0/4)`**에 모두 패배했으며, 심지어 단위가 0개였던 `skd001_dev1`의 `SKD_Unified (-0.4114)`보다도 나빴다!
  - 게다가 `E2` 종료 시 `mean_m1_joint_ko_nats = -0.1183`으로 **단위들을 껐을 때 오히려 M1 NLL이 개선**되는 공적응 잔차 드리프트가 발생했다!
  - 즉, `+0.1222 / +0.1424 nats`의 큰 내부 인과 격차는 **순수한 조합적 지식 촉진이 아니라, 프로브 중 동결된 부모 단위들의 잔차 오차를 Prior Bus가 보정·상쇄하는 데서 상당 부분 기인한 구조적 교란**이다!

### 2.2 타 환경 비교 (`E1`, `E3`, `E4`, `E5`, `E6`, `skd001_dev2`)

| 환경 | `Monolithic_Max` End NLL | `Legacy_RPC` End NLL | `SKD_Unified` End NLL | 핵심 관찰 |
|---|---:|---:|---:|---|
| **`E1_monolithic_dense`** (Probe AUC) | `-1.0229` (`+0.0234`) | `-1.1221` (`-0.1138`) | **`-1.2096` (`-0.1395`)** | 예상과 달리 소형 기저(`D=52`, 18.1k 활성, 2.95 GFLOPs)의 소표본 정규화 효과로 `SKD_Unified`가 `Monolithic_Max`를 `4/4` (`+0.1629 nats`), `Monolithic_Active`를 `3/4` (`+0.1560 nats`) 상회. 단, 지식 매개 기여는 미약(`Normal vs Blocked +0.0219, 2/4`). |
| **`E3_counterexample_local`** | **`-1.2723`** (`M2 Δ=-0.135`) | `-1.3264` (`M2 Δ=-0.313`) | `-1.2590` (`M2 Δ=-0.184`) | 9개 단위 형성. 블록 18 국소 반례 주입 시 **이산 강등 `0/4`**(학습 단계 Adam이 문맥 내부 단위를 즉시 재적응시켜 버려 CUSUM 강등이 아닌 연속 가중치 덮어쓰기로 흡수됨). M2 보존은 양호(열화 0, 오히려 개선). |
| **`E4_hard_chaotic_drift`** | `+0.3401` | `+0.3648` | `+0.3436` (0단위) | 예측대로 **양쪽 가설 모두 고전**하는 비반복 혼돈 드리프트 환경. |
| **`E5_null_noise`** | — | `+1.4346` (`0` Prov / `0` Cert) | `+1.4271` (`1` Prov / **`0` Cert**) | **오인증 `0건`** (사전 등록 C1 Null 조건 통과). |
| **`E6_reg_coupled_e3`** | `-0.9578` (`41.5k`, `6.89 GF`) | **`-0.9872`** (`19.6k`, `3.04 GF`) | `-0.9601` (`7`활성/**`1`인증**, `20.5k`, `3.25 GF`) | 절반의 활성 파라미터·FLOPs로 `Monolithic_Max`와 동등/근소 우위 회귀 연속성 확인. |

---

## 3. Stage S2 — 독립 능동 탐구 및 Yoked 경험 교환 (`E7_action_disambig` & `E5_null_noise`, `skd001_dev2`)

| 조건 (`E7_action_disambig`, 독립 전-행동공간 개입 평가) | 평균 Eval NLL ↓ | 평균 $R^2$ ↑ | Noisy-TV Decoy율 (<35% 목표) | 가설 식별 Probe율 |
|---|---:|---:|---:|---:|
| `Passive_Exogenous` (`SKD_Unified`) | `11.6395` | `0.5390` | `31.64%` | `2.72%` |
| `Passive_Monolithic` (`Monolithic_Max`) | `9.1028` | `0.5695` | `31.64%` | `2.72%` |
| `Random_BudgetMatched` (`SKD_Unified`) | `0.3217` | `0.7550` | `37.12%` | `65.41%` |
| **`Active_SKD_Inquiry` (`SKD_Unified`, Boltzmann)** | **`0.2608`** | `0.6632` | **`4.98%`** | **`71.21%`** |
| `Yoked_ActiveData_to_PassiveSKD` | `0.2608` | `0.6632` | (동일 궤적) | (동일 궤적) |
| `Yoked_ActiveData_to_SKD_NoMed` | `0.2464` | `0.6908` | (동일 궤적) | (동일 궤적) |
| **`Yoked_ActiveData_to_Monolithic`** | **`0.2237`** | `0.6664` | (동일 궤적) | (동일 궤적) |

### 핵심 정량 분해 (Phase A4)
1. **자기 선택 경험의 정보 가치 입증 (`C6` 사전 등록 기준 전원 통과!)**:
   - `Active_SKD_Inquiry vs Passive_Exogenous`: **`Δ = +11.3786 nats` (`4/4` 승, $d_z = +3.83$)** (기준 `>= +0.040`).
   - `Active_SKD_Inquiry vs Random_BudgetMatched`: **`Δ = +0.0609 nats` (`4/4` 승, $d_z = +1.43$)** (기준 `>= +0.030`, `skd001_dev1`의 탐욕 붕괴 `-0.1392`에서 Boltzmann 보정으로 완전 역전!).
   - **Noisy-TV 잡음 미끼 회피**: `Active` decoy율 **`4.98%`** (vs `Random 37.12%`, `Passive 31.64%`).
   - **Null 잡음 대조군 (`E5_null_noise`)**: `Active vs Passive = +0.0061 nats` ($R^2 = -0.061$), 인증 단위 `0건` — 허위 이득 없음.
2. **Yoked 경험 교환 분해 결과**:
   - `Yoked_ActiveData_to_Monolithic (0.2237)` vs `Passive_Monolithic (9.1028)` = **`+8.8791 nats` (`4/4` 승)**, 그리고 `Active_SKD` vs `Yoked_ActiveData_to_Monolithic` = `-0.0371 nats` (`1/4` 승).
   - **과학적 결론**: `E7`의 압도적 개선은 **SKD의 능동 탐구가 선택해 낸 경험 궤적의 높은 정보 가치**에서 나오며(단일망에 수동 주입해도 동일한 `+8.88 nats` 수혜), 동일한 능동 궤적 위에서 SKD 학습 동역학 자체가 단일망을 압도하지는 못했다.

---

## 4. 사전 등록 7대 역량 독립 판정 요약 (`H-OMEGA-SKD-001` CPU DEV)

| 역량 | 독립 판정 | 핵심 정량 근거 |
|---|---|---|
| **기계적·인과 불변량 (V1~V10)** | **`MECHANICAL_PASS` (10/10)** | 무부모 `0.0`, `b0=0.0`, 비선형 MLP Sham $R^2=-0.303$, dCor 붕괴, Fail-Closed 해시 |
| **C1. 자연 유용 지식 형성 & Null 거부** | **`DEV_PARTIALLY_SUPPORTED`** | `E2` 21활성/1인증, `E6` 7활성/1인증, `E5_null` **0인증**. 단 `E2` 종료 `joint_ko = -0.118` 공적응 드리프트 존재 |
| **C2. 문맥 의존 보존 및 재사용** | **`DEV_PARTIALLY_SUPPORTED`** | Stage 2 문맥 외 오강등 **`0건`**, 비활성 보존 **`434`블록** 달성. 그러나 `M1` 재등장 절대 NLL은 `Monolithic_ActiveMatched`에 `0/4` 열세 |
| **C3. 지식 매개 신규 학습 인과 촉진** | **`DEV_CONFOUNDED / NOT_PROVEN`** | 내부 개입은 `+0.1222 vs Blocked (4/4)` · `+0.1424 vs Sham (4/4)`이나, 절대 성능(`-0.3831`)이 `Monolithic` 및 `0-단위 dev1`보다 낮아 **동결 부모 상쇄 교란**으로 판정 |
| **C4. 조합적 생성 및 기준군 우월성** | **`DEV_FALSIFIED`** | `E2_comp_probe_A`에서 `Monolithic_ActiveMatched (0/4)`, `Monolithic_MaxMatched (0/4)`, `Legacy_RPC (0/4)`에 패배 (`E1` 우위는 소형 기저 정규화 효과) |
| **C5. 반복 지식 획득에 따른 재귀 성장** | **`DEV_CONFOUNDED / NOT_PROVEN`** | 내부 `b16→b48` 격차는 `4/4` 증가(`+0.077/+0.088 nats`)했으나 누적 동결 부모 수 증가에 따른 상쇄 효과와 미분리 |
| **C6. 자기 선택 경험의 정보 가치 (능동 탐구)** | **`DEV_SUPPORTED` (데이터 선택 기전 입증)** | `E7`에서 `Passive (+11.38 nats, 4/4)` 및 `Random (+0.0609 nats, 4/4)` 모두 상회, Noisy-TV decoy **`4.98%`**, `E5_null` 0인증. Yoked 분해로 **경험 선택의 정보 가치**임을 확증 |
| **C7. 반례 기반 국소 지식 수정** | **`DEV_NOT_SUPPORTED`** | `V6` 단위 시험은 1블록 강등 통과했으나, 실제 `E3` 온라인 학습에서는 Adam이 단위 가중치를 즉시 덮어써 이산 강등 `0/4` 발생 |
| **CUDA 검증 / GPU DEV / 독립 확증** | **`NOT_EXECUTED`** | CPU-only 실행; 잠금 확증 집합(`62001..62012`, `72001..72012`) 100% 보호 |
