# NOUS-JEPA R008-02 — 실험 결과 (R8-E1 … E8)

연구 ID NOUS-JEPA-FOUNDATION-008 · 2026-11-30 · 출처 `EXTERNAL_RESEARCH_AGENT` · 독립 DEV (확증 아님).

## 읽는 법

- 비 = 단위(독립 root/생애선)별 로그 오차비의 기하평균. 1보다 작으면 앞쪽 시스템이 낫다.
- [lo, hi]는 t 95% 구간, w/n은 앞쪽이 이긴 단위 수.
- 라벨 규칙은 01 문서 §9를 따른다.
- 원자료
  - 비교: `analysis_r008/R008_ANALYSIS.json`
  - 가설 판정: `R008_HYPOTHESES_AND_VERDICTS.json`
  - job 결과: `runs_r008/<EXP>/` (Drive `R008_runs.zip`)
- 실패 job: 첫 E3 실행 15건 (D8-07, 05 문서). 나머지는 모두 완료했다.

| 실험 | job | CPU-h (job 처리시간 합) |
|---|---|---|
| E1D (driver) + E1 | 36 + 120 | 3.96 + 12.12 |
| E2 | 240 | 10.43 |
| E3 (재실행) | 16 | 3.08 (실패한 1차 ≈ 2.5 추정, 미집계) |
| E4 (a + b) + E4M | 120 + 1 | 4.87 + 0.04 |
| E5 | 48 | 0.04 |
| E6 | 32 | 3.72 |
| E7 | 72 | 2.17 |
| E8 | 50 | 4.24 |
| **합계 (등록 job)** | **735** | **44.7** (목표 ≤ 60) |

자원 배분은 계획 50/25/15/10에서 벗어났다.

- 생성 (E2/E3): 13.5 h = 30%.
- 탐구 교차·통합 (E1D/E1/E4a/E8): 25.0 h = 56%.
- ASTRA/OMEGA (E4b/E4M/E5): 0.3 h ≈ 1%. 닫힌형이라 싸다.
- 추상·문맥 (E6/E7): 5.9 h = 13%.

경사 경로는 K2 메타학습 155 CPU-s만 썼다 (한도 10 CPU-h).

---

## R8-E1 — 경험 선택과 생성기의 인과 분리 (ChainWorld, root 960501–512)

**설계.**

- driver 3종이 64 에피소드 경험을 만든다.
  - Dkn: KFV + R007 knowledge 생성기.
  - Dleaf: KFV + leaf 생성기.
  - Dg: KFV + kfunc_gkc 생성기.
- 소비자 Core 3종 (leaf / kn / g)이 같은 O, A와 같은 propensity로 학습한다 (Yoked).
  - P: 수동 (균등 행동).
  - replayDkn: Dkn의 행동 순서를 새 잡음에서 재연.
- 이어서 16 에피소드를 교대 평가한다.
- 지표는 최종 NMSE (`final`, EVALUATOR)다.

| 비교 | 비 [95%] | w/n | 라벨 |
|---|---|---|---|
| Dkn:kn / P:kn | **0.22** [0.10, 0.49] | 11/12 | SUPPORT |
| Dg:g / P:g | **0.18** [0.07, 0.44] | 11/12 | SUPPORT |
| Dleaf:leaf / P:leaf | 0.48 [0.17, 1.34] | 10/12 | UNRESOLVED |
| P:kn / P:leaf | **2.00** [1.003, 4.00] | 1/12 | INFERIOR |
| P:g / P:leaf | 2.24 [0.96, 5.23] | 1/12 | UNRESOLVED |
| Dkn:g / Dkn:leaf | 0.69 [0.30, 1.60] | 8/12 | UNRESOLVED |
| Dg:g / Dg:leaf | 0.73 [0.40, 1.33] | 9/12 | UNRESOLVED |
| 자기 vs yoked (5개 비교) | 0.74 – 1.11 | — | 모두 UNRESOLVED |
| replayDkn:kn / Dkn:kn | 1.01 [0.36, 2.81] | 6/12 | UNRESOLVED |
| replayDkn:kn / P:kn | **0.23** [0.09, 0.55] | 9/12 | SUPPORT |

기능적 형성 (EVALUATOR, \|r\| ≥ 0.9, 12 생애 중):

| 셀 | gen1 | gen2 | gen3 | 정확한 골격 gen2 |
|---|---|---|---|---|
| P:leaf | 9 | 3 | 1 | 0 |
| P:kn / P:g | 0 / 0 | 3 / 3 | 6 / 6 | 0 / 0 |
| D*:leaf (3셀 합) | 27/36 | 33/36 | 20/36 | 0/36 |
| D*:kn, D*:g (6셀 합) | 33/72 | 68/72 | 52/72 | 6/72 |
| replayDkn:kn | 7 | 12 | 11 | 5 (gen3 정확 1) |

**해석.**

- **경험이 지배 요인이다.**
  - KFV가 고른 경험은 같은 생성기의 수동 경험보다 최종 오차를 4–5배 낮췄다.
  - 기능적 gen2 형성은 수동 3/12 대비 모든 생성기에서 10–12/12였다.
- **효과는 행동 순서에 실려 있다.** Dkn의 행동을 새 잡음에서 재연해도 원본과 구분되지 않고, 수동보다 4배 낫다.
  - 따라서 "경험의 가치"는 특정 잡음 실현이 아니라 Core가 고른 행동 계획에 있다.
- **지식 조건 생성기는 수동 데이터에서 해롭다.** P:kn은 P:leaf보다 2배 나쁘고, 정확한 gen1을 한 번도 만들지 못했다.
  - 원인: 부모가 될 올바른 gen1이 없는 상태에서 잘못된 기초 위에 자식을 짓는다 (계보에서 gen2+ 입장이 있다; 03 문서).
- **KFV 데이터 위에서는 순서가 뒤집혀 지식 생성기가 약간 낫다** (0.69–0.73). 구간은 1을 포함한다.
- **정확한 gen2 골격은 지식 생성기에서만 생겼다** (11/108 생애, leaf 0/48).
- **Core 자신의 탐구로 만든 경험이 다른 Core의 탐구 경험보다 낫다는 상호작용은 보이지 않았다.**

## R8-E2 — 큰 후보 공간에서의 생성기 비교 (CompWorld8, root 960601–610)

**설계.**

- 수동 64 에피소드, 최대 깊이 5.
- 라운드당 pool 240, 선별 30 (모든 생성기 동일).
- 12 팔 × 2 세계 × 10 root.

| NMSE@64 기하평균 | comp8 | comp8h |
|---|---|---|
| kfunc | **0.040** | 0.087 |
| kfunc_gkc (KC-LOOM-G) | 0.042 | 0.088 |
| ├ 부모 none / wrongbind / unrelated / random_deep | 0.042 / 0.040 / 0.039 / 0.042 | 0.087 / 0.087 / 0.084 / 0.088 |
| knowledge (R007) | 0.047 | 0.091 |
| beam (지식 없는 직접 탐색) | 0.051 | 0.096 |
| enum_resid | 0.053 | 0.092 |
| random_resid | 0.070 | 0.081 |
| kfunc_cpred | 0.073 | 0.085 |
| kfunc_shadow | 0.091 | 0.092 |

| 비교 (NMSE@64) | comp8 | comp8h |
|---|---|---|
| kfunc_gkc / enum_resid | 0.80 [0.56, 1.13] 7/10 UNRESOLVED | 0.95 [0.89, 1.01] NONINFERIOR |
| beam / kfunc_gkc | 1.22 [0.87, 1.71] UNRESOLVED | **1.10 [1.006, 1.20] INFERIOR** |
| 부모 대조 / normal (4종) | 0.94–1.00, 모두 UNRESOLVED | 0.96–1.00, 모두 NONINFERIOR |
| kfunc / kfunc_gkc | 0.96 NONINFERIOR | 0.99 NONINFERIOR |
| kfunc_cpred / kfunc_gkc | 1.74 [0.61, 4.95] UNRESOLVED | 0.98 NONINFERIOR |
| kfunc_shadow / kfunc | 2.28 [0.89, 5.86] UNRESOLVED | 1.06 UNRESOLVED |

형성 (EVALUATOR):

- 참 구조 형성이 거의 없다. 어느 팔이든 gen1은 0–2/10이고, gen2–gen4는 0/10이다 (정확·기능 모두).
- comp8h에서 random_resid가 side branch를 1/10 형성했다.

**해석.**

- KC-LOOM-G 생성기는 직접 탐색 (beam)보다 낫다. comp8h에서는 INFERIOR가 판정되었다.
- R007 열거 대비 이득은 comp8에서 20% 수준이지만 판정되지 않았다.
- **부모 내용 대조가 모두 normal과 구분되지 않는다.**
  - 이득은 부모 지식의 내용이 아니라 pool 구조 (COMPOSE/MODIFY 후보 + 잔차 순위)에서 온다.
  - 다만 참 구조가 거의 형성되지 않아, 부모 내용이 중요해질 조건 자체가 생기지 않았다.
  - H8-6은 반증이 아니라 **검정력 없음**이다.
- GKC 가중은 kfunc와 같다 (0.96–0.99). GKC 율이 제안 순서를 바꿀 만큼의 생성적 신용이 생애 안에 쌓이지 않았다 (E3 참조).
- SHADOW 부모는 comp8에서 크게 나빴다 (2.3배, 구간 넓음). 미입장 항목의 자식이 pool을 잠식한다.

## R8-E3 — 생성적 기여 측정 (root 960701–708 × comp8/comp8h)

**설계.**

- t₀ = 24에서 Core를 복제한다.
- 입장 나무 (C_pred 상위 ≤ 6)마다 생성 경로만 막은 생애를 같은 경험으로 64까지 진행한다.
- C_gen_true = log NMSE64(제거) − log NMSE64(기준). 01 문서 §2.

| | comp8 (22항목) | comp8h (14) | 전체 (36) |
|---|---|---|---|
| C_gen_true > 0.02 | 3/22 | 2/14 | **5/36** |
| C_gen_true 평균 | −0.0003 | −0.016 | −0.006 |
| Spearman(C_pred_t0, C_gen_true) | 0.04 | −0.13 | −0.02 (p 0.92) |
| Spearman(GKC_t0, C_gen_true) | 0.25 | 0.12 | 0.18 (p 0.28) |
| Spearman(GKC_64, C_gen_true) | 0.00 | −0.07 | −0.03 |
| 전부 제거 / 기준 (NMSE64) | 0.99 NONINFERIOR | 0.96 NONINFERIOR | 0.97 [0.93, 1.02] NONINFERIOR |

- t₀ 항목 36개 중 참 구조와 일치한 것은 0개다.
- 낮은 C_pred·높은 C_gen 항목은 1개 (`gate(x3,2)`: C_pred 0.04, C_gen 0.16)다.
- 높은 C_pred·C_gen ≤ 0 항목은 다수다.

**해석.**

- 24 에피소드 시점의 수동 지식은 이후 생성에 사실상 기여하지 않는다 (전부 제거해도 0.97).
- 측정할 생성적 신호가 없으므로 GKC와 C_pred의 순위 비교 (H8-9)는 결정되지 않는다.
- "예측 신용 ≠ 생성 신용"은 방향상 보이지만 (C_pred 높고 C_gen 0인 항목들) 신호 크기가 작다.

## R8-E4a — 숨은 모드 세계의 탐구 (R006 Core, root 960801–808)

R7-E3에서 KFV가 균등 탐구보다 나빴던 modek 세계와, gate 세계를 다시 봤다.

| 정책 / uniform | modek u | modek final_u | gate u | gate final_u |
|---|---|---|---|---|
| kfv_adapt | 0.90 UNRES | 1.44 UNRES | 0.86 NONINF | **0.87 [0.76, 0.99] SUPERIOR_SMALL** |
| kfv_belief | 0.72 UNRES | 0.98 UNRES | 0.97 NONINF | 0.90 NONINF |
| kfv_mix | 1.23 UNRES | 1.22 UNRES | 0.91 NONINF | 0.96 NONINF |
| kfv_op (R007) | 0.81 UNRES | 1.11 UNRES | 0.96 UNRES | 0.89 NONINF |

- modek의 kfv_mix `later`는 1.20 INFERIOR다.
- kfv_adapt가 균등을 고른 에피소드 수 (root별): modek 3–12, gate 5–11.
- 모드 식별 (state_id, EVALUATOR): modek에서 uniform 0.68, kfv_belief 0.68, kfv_adapt 0.60.

**해석.**

- gate에서는 적응 혼합이 균등보다 작게 낫다.
- modek에서는 모든 정책의 구간이 넓어 결론이 없다.
  - R7-E3의 "KFV가 균등보다 나쁘다"는 결과는 R008 root에서 재현되지도, 해소되지도 않았다 (kfv_op 1.11 UNRESOLVED).
- 믿음 인식 (kfv_belief)이 modek에서 모드 식별을 균등 수준으로 유지한 유일한 정책이다.

## R8-E4b — ASTRA K2 (공식 LC) vs 독립 EM (W2, root 960811–818, 12 법칙)

ASTRA K2와 EBOF 상속은 04 문서에서 다룬다.

| support 정책 | K2_meta | K2_init | EM2 | POLY |
|---|---|---|---|---|
| uniform — query MSE | **0.098** | 0.147 | 0.403 | ≈ 0.33 |
| uniform — z_corr (EVALUATOR) | 0.18 | 0.19 | — | — |
| k2_inquiry — query MSE | 0.108 | 0.148 | 0.389 | — |
| k2_inquiry — z_corr | **0.40** | 0.42 | — | — |

| 비교 | 비 [95%] | 라벨 |
|---|---|---|
| K2_meta / EM2 (uniform) | **0.24** [0.21, 0.28] 8/8 | SUPPORT |
| K2_init / EM2 | 0.36 [0.32, 0.42] 8/8 | SUPPORT |
| K2_meta / K2_init | 0.67 [0.61, 0.74] 8/8 | SUPPORT |
| K2_meta / POLY | 0.29 8/8 | SUPPORT |
| k2_inquiry / uniform (K2_meta) | 1.10 [1.04, 1.16] 1/8 | INFERIOR |
| k2_inquiry / uniform (K2_init) | 1.01 | NONINFERIOR |
| extreme / uniform (K2_meta) | 1.40 | INFERIOR |

**해석.**

- 공식 K2가 독립 EM 모드 모형보다 3–4배 낫다.
- DEV 법칙 위 메타학습 (90단계에서 조기 종료)이 추가로 33% 낫다. 이는 같은 법칙족의 분포 내 메타학습이다.
- K2 탐구 (모드 판별 행동)는 모드 식별 상관을 0.18 → 0.40으로 올리지만, query 적합은 10% 나빠진다.
  - 식별과 예측 사이의 교환이며, E4a의 modek 관찰과 같은 방향이다.

## R8-E5 — OMEGA 시간 표현 (6 가족 × root 960901–908)

| 가족 | TT_temporal_knowledge / OMEGA Compact (위험) | 라벨 |
|---|---|---|
| delay | **0.066** [0.044, 0.10] 8/8 | SUPPORT |
| variable | **0.12** [0.09, 0.17] 8/8 | SUPPORT |
| short | 0.69 [0.39, 1.25] 7/8 | UNRESOLVED |
| markov | 1.40 [0.89, 2.19] | UNRESOLVED |
| integrator | 1.57 [1.04, 2.36] 1/8 | INFERIOR |
| impossible | 1.23 [1.05, 1.44] | INFERIOR |

2×2 분해 (위험비):

| 가족 | 표현 이득 (temporal / r7 연산, 같은 knowledge 생성기) | 생성기 이득 (knowledge / enum, 같은 temporal 연산) | 직접 커널 은행 대비 |
|---|---|---|---|
| delay | 0.031 SUPPORT | 1.06 UNRES | 0.21 SUPPORT |
| variable | 0.11 SUPPORT | 0.81 UNRES | 0.20 SUPPORT |
| integrator | 0.58 UNRES | 1.12 UNRES | 0.40 SUPPORT |

- history_gru는 긴 가족에서 Compact보다 10–36배 나쁘다.

**해석.**

- R7-GC의 표현 격차 중 지연·가변 지연은 **표현 (연산 목록) 때문**이었다. lag/win 연산을 넣자 Compact를 넘었다.
- 생성기는 기여하지 않았다.
- 적분기 가족은 여전히 Compact에 진다. `sum`은 있지만 행동 조건 적분 (행동마다 다른 이득)을 한 나무로 표현하지 못한다.
- 패킷에 대한 능동 탐구 주장은 하지 않는다 (지시서).

## R8-E6 — 생애 간 도식 (ChainLife, root 961001–008)

**설계.** 4 생애를 이어서 산다.

1. base.
2. perm + 행동 개명.
3. + 시간척도 (극 0.7).
4. + 부분 공유 (ylead z).
5. 추가로 Lin4 탐침.

각 생애는 48 에피소드다.

| 비교 (perm+rename 생애) | NMSE@16 | NMSE@48 |
|---|---|---|
| schema / fresh | 1.01 [0.98, 1.05] 0/8 NONINFERIOR | 0.72 [0.46, 1.13] 3/8 UNRESOLVED |
| schema_gkc / fresh | 1.01 (schema와 동일) | 0.73 UNRESOLVED |

| schema_mod 비교 (NMSE@48) | timescale 생애 | partial 생애 |
|---|---|---|
| schema_mod / schema | 1.06 UNRES | 1.34 UNRES |
| schema_mod / fresh | 1.05 UNRES | 1.64 UNRES |

- 탐침 (Lin4): schema / fresh = 1.00. 도식이 맞지 않으면 아무것도 하지 않는다 (재입장 0.1).
- 재입장된 도식 인스턴스 (생애당 평균):

| | perm+rename | timescale | partial |
|---|---|---|---|
| schema | 1.1 | 0.9 | 2.1 |
| schema_mod | 2.0 | 1.9 | 3.1 |

**해석.**

- 도식은 개명·계수 변경 뒤에도 재입장한다. 그러나 초기 (16) 이득은 없고, 48 시점의 28% 개선도 판정되지 않았다.
- 수정 가능한 도식은 재입장을 늘리지만 오차를 줄이지 못했다.
- GKC 순서 방문은 schema와 같은 결과를 냈다. 생애 간 생성 율 차이가 없었다.

## R8-E7 — 문맥 구조를 Core 자신의 손실로 선택 (root 961101–106)

select vs 각 root에서 사후적으로 가장 좋았던 고정 구조:

| 시나리오 | noncomm | poly |
|---|---|---|
| ABA | 1.04 UNRES (library 96% 선택) | 2.02 [0.84, 4.82] UNRES (library 82%) |
| ABC | 1.12 [1.00, 1.24] UNRES | 2.02 UNRES |
| drift | 1.04 UNRES (embed 75%) | **1.28 [1.03, 1.59] INFERIOR** |
| rdrift | 1.00 NONINF (embed 100%) | 1.04 UNRES |
| partial | 1.04 NONINF | 1.52 UNRES |
| mixed | **0.89 [0.85, 0.92] 6/6 SUPERIOR_SMALL** | 0.90 UNRES |

- select는 구조가 바뀌는 mixed 시나리오에서 어느 고정 구조보다 낫다.
- select는 forget보다 11/12 시나리오에서 SUPPORT다 (drift_poly만 1.16 UNRESOLVED).
- mix (가중 평균)는 대부분 select보다 나쁘다.

**해석.**

- Core는 자기 손실만으로 이산 (ABA/ABC → library)과 연속 (drift → embed)을 맞게 고른다.
- noncomm에서는 최선의 고정 구조에 근접하고, 혼합 환경에서는 그것을 넘는다.
- poly에서는 소수의 잘못된 전환이 큰 비용을 낳는다 (embed가 library보다 5–14배 나쁜 세계).

## R8-E8 — 통합 KC-LOOM-G (CompWorld8 능동, root 961301–310)

| 비교 | final | NMSE@64 |
|---|---|---|
| kfvgen_g / kfv_r7 (R007 통합 주기) | 0.98 [0.77, 1.24] UNRES | 1.09 UNRES |
| kfvgen_g / kfv_g | 0.98 UNRES | 1.00 UNRES |
| kfvgen_g / passive_g | **0.78 [0.62, 0.97] 7/10 SUPPORT** | 0.86 UNRES |
| kfv_r7 / passive_g | 0.79 SUPPORT | 0.80 NONINF |
| kfv_g / passive_g | 0.79 NONINF (final_alt 0.76 SUPPORT) | 0.87 UNRES |

계보 깊이 (Core 쪽, 생애 평균):

| 변형 | 입장 | 자식 있는 항목 | 손자 있는 항목 | gen ≥ 2 입장 생애 |
|---|---|---|---|---|
| kfvgen_g | **9.5** | **3.3** | **1.1** | **8/10** |
| kfv_g | 7.5 | 2.0 | 0.6 | 5/10 |
| kfv_r7 | 6.0 | 1.6 | 0.3 | 2/10 |
| passive_g | 5.8 | 1.6 | 0.0 | 0/10 |

기능적 형성 (EVALUATOR):

- kfvgen_g: gen2 2/10, gen3 1/10, gen4 1/10, side 1/10.
- diverse_g: gen2 3/10, gen3 1/10, gen4 1/10.
- kfv_g: 0. kfv_r7: gen2 1/10.

**해석.**

- 능동 탐구는 수동보다 20% 낫다.
- 생성적 탐구 항은 Core가 **더 깊은 계보를 짓게** 만든다. 손자 1.1 대 0.3이고, gen ≥ 2 입장 생애는 8/10 대 2/10이다.
- 그러나 그 깊은 지식이 참 구조와 일치하는 경우는 드물고, 오차는 R007 주기와 같다.
- **계보 깊이는 생성 능력의 증거가 아니다.** 깊이를 만드는 것과 맞는 깊이를 만드는 것은 다르다.
