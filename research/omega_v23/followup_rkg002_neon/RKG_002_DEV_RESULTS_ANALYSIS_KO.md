# ProtoMind-OMEGA v2.3-RPC (RKG-002) — 사전 등록 CPU DEV 100생애 결과 분석 및 3수준 독립 판정

- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 실행 범위: **사전 등록 `RKG_002_FOLLOWUP_DEV_CONTRACT.json` 전 100생애 (`100/100` 완료, 오류 0건)**
  - DEV 시드 `[51001, 51002, 51003, 51004]` 및 DEV 프로브 `novel_coupled_probe_A` 전용.
  - 확증 시드 `62001..62012` 및 `novel_coupled_probe_B_confirm` **완전 미접촉 (`NOT_EXECUTED`)**.
  - 실행 환경: Windows CPU-only (`PyTorch 2.12.1+cpu`, 16코어, CUDA 미실행 → **CUDA 검증 및 GPU DEV는 `NOT_EXECUTED`**).
- 원시 데이터: `cpu_dev_results/rkg002_dev1/jobs/*.json` (100개), 요약 원장: `cpu_dev_results/rkg002_dev1/summary_rkg002_dev1.json`.

---

## 1. 기계적 검증 및 Phase A 인과 불변식 판정: **`MECHANICAL_PASS` (15/15)**
`verify_v23_rpc_mech.py` (CPU, 31.84s)에서 15/15 전 항목 통과:
- **A1 (무부모 No-Op)**: 부모 0개일 때 `Normal vs Acq_Blocked = 0.0`, `Normal vs InfoDestroyed_Sham = 0.0`.
- **A2 (자기 경로 완전 격리)**: `Acq_Blocked`에서 부모 상태 섭동 시 `phi_k`/`W_self` 누출 정확히 `0.0`, Prior Knowledge Bus(`W_bridge, comp1, shift, beta_call`) 기울기 정확히 `0.0`, 기존 부모 추론 `b0` NLL 차이 `0.0`.
- **A3 (정보 파괴형 용량 일치 Sham)**: `norm_sum_diff = 0.0`, 선형 표적 test $R^2$가 Normal `1.0000` → Sham `-0.0260`으로 완전 파괴 (기존 고정 직교 회전의 `1.0000` 누출 해결).
- **A4 (복원·해시·재개)**: `Restored vs Blocked` 전반부(블록 0..4) 최대 차이 `0.0`, 전체 Phase A+B trajectory SHA-256 일치, Shadow HOLD 회수 절단 충격 `0.0`, 8개 암 설정 100% 상이, `stage_probes` 체크포인트 영속화 및 불균등 재개 검증 통과.

---

## 2. ExpA 주실험 — 3단계 커리큘럼 후 신규 프로브 학습 (`novel_coupled_probe_A`, N=4 DEV roots)

| 모델 암 | Balanced End NLL | Stage3 End NLL | Probe AUC (Normal) ↓ | Probe AUC (Blocked) | Probe AUC (Sham) | Prov / Cert 승격 | 종료 활성 슬롯 | C6 강등 (<=3blk) | 활성 Params | 평균 시간 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C0_Replay_Monolithic`** | **`-0.268352`** | **`-0.385617`** | **`-0.464536`** | — | — | 0 / 0 | 0 | — | 18,452 | 42.5s |
| `L_Legacy_B3_RKOA` | `-0.179970` | `-0.271686` | `-0.302156` | `-0.291337` | `-0.284857` | 0 / 23 | 23 | **0/4** | 17,344 | 692.8s |
| `L_Legacy_C3_CKP_EBRD` | `+0.005552` | `-0.281629` | `-0.286183` | `-0.289784` | `-0.291815` | 0 / 2 | 1 | 3/4 | 10,723 | 79.1s |
| **`M_Unified_RPC`** | `-0.201393` | `-0.378357` | `-0.277117` | `-0.276506` | `-0.276562` | **6 / 0** (10강등/5복귀) | 1 | **3/4** | 11,071 | 141.9s |
| `A_Provisional_Only` | `-0.208469` | `-0.379199` | `-0.275326` | `-0.267219` | `-0.274560` | 6 / 0 | 6 | **0/4** | 12,465 | 185.7s |
| `M_Unified_NoKML` | `-0.180240` | `-0.353996` | `-0.263428` | `-0.263428` | `-0.263428` | 7 / 0 (10강등/6복귀) | 3 | **4/4** | 11,420 | 127.2s |
| `B_CertDemote_Only` | `-0.214029` | `-0.378985` | `-0.251804` | `-0.251804` | `-0.251804` | 0 / 0 | 0 | **4/4** | 10,374 | 78.5s |
| `C2_Replay_Only` | `-0.214335` | `-0.375246` | `-0.248961` | — | — | 0 / 0 | 0 | — | 8,980 | 55.8s |

### 핵심 해석
1. **Run 1의 `C2 > C3` 절단 충격 완전 해소**: Shadow HOLD(`w_infer = 0.0`) 도입으로 `M_Unified_RPC (-0.2771)`와 `A_Provisional_Only (-0.2753)`가 `C2_Replay_Only (-0.2490)` 및 `M_Unified_NoKML (-0.2634)`를 상회했다 (Run 1에서 `C3`은 `+0.3393` vs `C2 +0.2423`으로 크게 패배).
2. **치명적 대조군 반례 — `C0_Replay_Monolithic (-0.4645)`의 압승**: Run 1에서 리플레이 부재로 교란됐던 단일망 대조군에 동일한 `L_inner` 앵커 리플레이를 부여하자, **`C0_Replay_Monolithic`이 4/4 root 전원(`-0.822, -0.796, -0.375, +0.135`)에서 모든 모듈형 아키텍처를 `-0.162 ~ -0.187` NLL 격차로 압도했다!**
3. **인과 개입 교정 후 지식 매개 학습 촉진 효과의 미미함**:
   - `M_Unified_RPC`: ITT `Blocked - Normal = +0.000612`, `Sham - Normal = +0.000556` (3/4 root가 Stage 전환 중 CUSUM 강등으로 블록 64 시점 활성 슬롯 0개, 1/4 root `51004`에서만 `+0.00245 / +0.00222`).
   - `A_Provisional_Only` (6개 PROVISIONAL 유지, `joint_ko` 4/4 양성): `Blocked - Normal = +0.008107`, **`Sham - Normal = +0.000765`**!
   - `L_Legacy_B3_RKOA` (23개 슬롯, 인과 부모 39개): `Blocked - Normal = +0.010819` (3/4 승), `Sham - Normal = +0.017299` (3/4 승) — 교정된 대조군 하에서 사전 등록 실질 기준(`>= 0.030` NLL 또는 `>= 10%`) 미달!

---

## 3. ExpC (`coupled_e3` 망각 방지) 및 ExpD (부정·오지식 대조군)

### ExpC `coupled_e3` (64블록, root `51002` Episode 15 반례 포함)
| 모델 암 | 평균 B64 NLL ↓ | 평균 B64 MSE ↓ | `r51002` B48→B64 | `r51002` Δ (<=0.10 목표) | 종료 Prov / Cert | Joint KO |
|---|---:|---:|---:|---:|---:|---:|
| `C0_Replay_Monolithic` | **`-0.839635`** | **`0.068431`** | `-0.8139 → -0.6569` | `+0.157035` | 0 / 0 | — |
| **`M_Unified_RPC`** | `-0.807537` | `0.072625` | `-0.7507 → -0.6666` | **`+0.084016` (최우수, S3 통과)** | **0 / 1** | **`+0.545065`** |
| `C2_Replay_Only` | `-0.770143` | `0.075106` | `-0.8840 → -0.5761` | `+0.307887` | 0 / 0 | — |
| `M_Unified_NoKML` | `-0.764974` | `0.076567` | `-0.7287 → -0.5383` | `+0.190396` | 1 / 0 | `+0.041497` |
| `L_Legacy_B3_RKOA` | `-0.597191` | `0.111929` | `-0.6729 → -0.5239` | `+0.148935` | 0 / 24 | `+0.669906` |

- `M_Unified_RPC`는 `coupled_e3`에서 **자연적으로 `HOLD → PROVISIONAL → CERTIFIED` 통계 인증(1건, `joint_ko = +0.545`)**을 달성했고, 초임계 에피소드 충격 시 자동 `DORMANT` 강등 후 정상 레짐 복귀 시 자동 `CERTIFIED` 재활성화를 보였으며, `root 51002` B48→B64 망각 방지에서 **전 5개 암 중 유일하게 `Δ <= 0.10` (`+0.0840`)**을 충족했다!
- 반면 초임계 도메인 커널 분리는 여전히 미흡했다 (`subcritical nu = 0.9922`, `supercritical nu = 0.8682`, `supercritical abstain = 0.0%`).

### ExpD 부정·오지식 대조군 (`null`, `nuisance_coupled`, `episode_random`)
| 환경 | `L_Legacy_B3_RKOA` (Cert / NuisDom) | `A_Provisional_Only` (Prov / Dem) | **`M_Unified_RPC` (Prov / Cert / Dem / NuisDom)** |
|---|---|---|---|
| `null` | 0 / 0 | 0 / 0 | **0 / 0 / 0 / 0** |
| `nuisance_coupled` | 16 / **3 (오염!)** | 5 / 0 | **3 / 1 / 4 / 0 (오염 0건!)** |
| `episode_random` | **24** / 0 (0 강등) | 8 / 0 | **6 / 0 (인증 0건!) / 8 강등 / 0** |

---

## 4. 3수준 독립 과학 판정 (RKG-002 DEV)

| 평가 수준 | 최종 판정 | 핵심 근거 |
|---|---|---|
| **기계적·Phase A 인과 불변식** | **`MECHANICAL_PASS`** | 15/15 전 항목 통과 (`A1=0.0`, `A2=0.0`, `A3 R^2=-0.026`, `A4 Restored=0.0`, `M2 amputation=0.0`). |
| **Level 1 (자연 형성 유용 지식 · 오지식 거부 · 망각 방지)** | **`DEV_PARTIALLY_SUPPORTED`** | `null`/`episode_random` 인증 0건, `nuisance` 오염 인증 0건, `C6` 3/4 빠른 강등, `coupled_e3` 자연 `CERTIFIED`(`KO=+0.545`) 및 `r51002` 최우수 망각 방지(`+0.084`). 단, 비정상 3단계 커리큘럼에서 스테이지 전환 시 조기 강등으로 종료 활성 슬롯이 1개로 축소되고 초임계 도메인 `abstain`이 0%로 미달. |
| **Level 2 (기존 지식의 신규 학습 인과적 촉진)** | **`DEV_FALSIFIED`** | Phase A 교정 후 `M_Unified_RPC`의 `Normal vs Blocked/Sham` ITT 이득(`+0.0006`)은 0에 근접; 강등을 끈 `A_Provisional_Only`(`+0.0008 vs Sham`)와 `L_Legacy_B3`(`+0.0173 vs Sham`)도 사전 등록 기준(`>=0.030`) 미달이며, 동등 예산 `C0_Replay_Monolithic (-0.4645)`에 전 root 패배. |
| **Level 3 (누적 지식에 따른 반복적 재귀 학습 성장)** | **`DEV_FALSIFIED`** | `b20 → b40 → b64` 단조 개선 실패(`-0.169 → -0.332 → -0.277`), `Normal-Blocked` 인과 격차 미증가, `ExpB` cold-start 대비 `M_Unified_RPC (-0.1944)` ≈ `M_Unified_NoKML (-0.1983)`. |
| **CUDA 검증 / GPU DEV / 독립 확증 (`62001..62012`)** | **`NOT_EXECUTED`** | 로컬 CPU-only 환경; 확증 시드·환경 완전 동결 보호 유지. |
