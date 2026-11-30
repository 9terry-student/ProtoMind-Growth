# NOUS-JEPA R007-02 — 실험 결과

연구 ID NOUS-JEPA-FOUNDATION-007 · 2026-11-30 · 독립 DEV 연구 (확증 아님).

**읽는 법**
- 단위는 독립 root 또는 생애선이다.
- 비 = 단위별 오차비의 기하평균 [t 95% 구간]. 비 < 1이면 앞 체계의 오차가 더 작다.
- 라벨: SUPPORT / SUPERIOR_SMALL / NONINFERIOR / INFERIOR / UNRESOLVED (R007-01 §8).
- NMSE는 EVALUATOR_ONLY이고, 전향 손실은 Core 쪽이다.
- 원시 결과는 `runs_r007/<EXP>/`, 집계는 `analysis_r007/R007_ANALYSIS.json`, 판정은 `R007_HYPOTHESES_AND_VERDICTS.json`에 있다.

## R7-E1 사용 지평 정합 (생애선 8 × 4 계열, 32 job)

**R006 실패 재현.** 1단계 λ(functional_h1)는 fresh보다 나빴다 (재사용 생애, NMSE@20):

| 계열 | 비 | 판정 |
|---|---|---|
| permpoly | 1.65 [1.22, 2.23] | INFERIOR |
| permcomm | 1.32 [1.22, 1.44] | INFERIOR |

**사용 지평 λ (h10) vs 1단계 λ (h1):**

| 계열 | NMSE@20 비 | 판정 | 10단계 전향 비 |
|---|---|---|---|
| permpoly | 0.63 [0.47, 0.84] | SUPPORT (8/8) | 0.93 SUPERIOR_SMALL |
| permcomm | 0.84 [0.75, 0.95] | SUPERIOR_SMALL | 0.97 |
| pendfam | — | 차이 없음 | — |
| polyfam | — | 차이 없음 | — |

**h10 vs fresh.**
- permpoly: 1.04 [0.93, 1.16]으로 더는 열세가 아니다.
- permcomm: 1.12 [1.04, 1.20]으로 여전히 INFERIOR다. 열세 폭은 32%에서 12%로 줄었다.
- pendfam: NMSE@5 0.80 SUPPORT. 재사용 이득은 그대로 남았다.

**나머지 λ 규칙.**
- adapt(메타 FTL)와 mh(다지평)는 h10과 거의 같다. permpoly 0.65 / 0.67, permcomm 0.85 / 0.87.
- 평균 λ: permpoly에서 h1이 3.98, h10이 2.07. 1단계 규칙이 옛 지식을 과신했다.

**지평 정합 입장.** 1단계 원장 신용(fresh_adm1)은 H=10 신용보다 나빴다.
- polyfam 1.05 [1.01, 1.09] INFERIOR
- permpoly 1.03 [1.01, 1.06] INFERIOR

작지만 일관된 방향으로 입장 지평 정합을 지지한다.

## R7-E2a 국소(상태 조건) 전문가 신용 (pend·poly·hidden × 8, 24 job, 등록 gradient 예산 사용)

| 비교 | pend shift@40 | poly u@40 | poly shift@40 | hidden shift@40 |
|---|---|---|---|---|
| support / mpp | 1.03 UNRESOLVED | 1.34 INFERIOR | 2.38 INFERIOR | 2.08 UNRESOLVED |
| local_win / mpp | 1.05 | 1.33 INFERIOR | 2.39 INFERIOR | 2.36 INFERIOR |
| local_step / mpp | 1.08 | 1.78 INFERIOR | 2.88 INFERIOR | 4.37 INFERIOR |
| kcl:mpp / kc:mpp (LOC 추가) | 1.03 | 1.03 NONINFERIOR | 1.10 | 0.99 NONINFERIOR |
| kc:mpp / ESN_L | **2.87 INFERIOR** | 0.20 SUPPORT | 0.10 SUPPORT | 0.10 SUPPORT |

- **국소 신용은 진자 외삽을 고치지 못했고, 다른 세계에서는 해가 되었다.** 국소 근방의 증거는 전체 증거보다 적어 분산이 크다. 외삽 오차는 지지 범위 밖에서 생기므로, 근방의 증거로는 그 오차를 재지 못한다.
- KC-LOOM-P(mpp)는 poly·hidden에서 ESN보다 5–10배 낫다. pend에서는 여전히 2.9배 나쁘다 (R006 2.7배와 같은 수준).
- LOC(공유 + 국소 잔차)는 pend shift에서 0.92(미결)로 가장 좋았지만, poly에서는 크게 나빴다 (5.8–17배).

## R7-E2b 연속·부분 공유 문맥 (5 시나리오 × 3 세계 × 6 root, 90 job)

비 = 변화 직후(체크포인트 21/22/25/41/42/45) NMSE를 library:inf(R006 최선)와 비교한 값.

| 시나리오·세계 | embed | forget | shared_resid:inf | branch:inf |
|---|---|---|---|---|
| drift noncomm | **0.12 SUPPORT** | 0.34 SUPPORT | 4.8 INFERIOR | 6.2 INFERIOR |
| drift poly | **0.24 SUPPORT** | 0.22 SUPPORT | 1.9 INFERIOR | 2.5 INFERIOR |
| drift pend | 0.60 SUPPORT | 0.68 | 0.65 SUPPORT | 0.71 SUPPORT |
| rdrift noncomm | **0.067 SUPPORT** | 1.02 | 1.47 | 1.66 INFERIOR |
| rdrift poly | **0.20 SUPPORT** | 0.41 SUPPORT | 0.85 | 0.80 |
| ABA noncomm / poly | 1.5 / 8.5 INFERIOR | 98 / 52 INFERIOR | 53 / 36 INFERIOR | 14 / 11 INFERIOR |
| ABC noncomm / poly | 1.6 / 8.4 INFERIOR | 37 / 16 INFERIOR | 97 / 47 INFERIOR | 136 / 83 INFERIOR |
| partial noncomm / poly | 1.7 / 3.4 INFERIOR | 58 / 16 INFERIOR | 27 / 9 INFERIOR | 12 / 5 INFERIOR |

- **연속 표류에는 매개 연산자(embed)가 옳은 구조다.** 반복 표류에서 library:inf보다 5–15배 낫다. 이산 라이브러리는 표류를 조각난 문맥들로 근사하므로 진다.
- **이산 전환(ABA, ABC, 부분 전환)에서는 이산 문맥 + 항목별 믿음(library:inf)이 여전히 가장 좋고 oracle과 같다.** embed는 둘째지만 noncomm에서도 1.5–1.7배 나쁘다.
- **부분 공유 가설(shared_resid)은 지지되지 않았다.** 행동 하나만 바뀐 partial에서도 공유 잔차 축소는 9–27배 나빴다. 전체 경험의 연산자로 축소하면 바뀐 행동의 옛 값이 새 문맥에 스며든다.
- branch(옛 문맥 상속)도 마찬가지로 나빴다. 수정이 분기보다 낫다는 증거는 없다.
- pend에서는 모든 체계가 비슷하다. 비선형 오차가 문맥 오차보다 크다.

## R7-E3 지식 형성 가치(KFV) 탐구

**E3a** (modek·gate·pend × 5 root × 7 정책, 105 job, 닫힌 형식)

| 비교 | modek | gate | pend |
|---|---|---|---|
| kfv_op / hcd_op (u) | 0.58 | 0.94 | 0.97 |
| kfv_op / hcd_op (이후 학습) | **0.79 SUPPORT** | 0.99 | 0.97 |
| kfv_op / uniform (u) | 1.60 | 1.00 | 0.55 |
| kfv_op / uniform (shift) | 1.39 | 0.99 | **0.18 SUPPORT** |
| diverse / uniform (shift) | 1.42 | 1.16 | **0.19 SUPPORT** |
| kfv_op / diverse (이후 학습) | 1.09 | 0.89 NONINFERIOR | **0.43 SUPPORT** |
| kfv_hcd / hcd (u) | 0.59 | 1.11 | 0.92 |

- **사용 가중 KFV는 R006 I_op(어디서나의 연산자 정보)보다 낫거나 같았다.** modek 이후 학습 0.79 SUPPORT. 나쁜 세계는 없었다.
- **그러나 modek에서는 균등 정책이 모든 능동 정책보다 좋다** (hcd 3.1배, kfv_op 1.6배). 숨은 모드가 있는 세계에서 계획 질문이 경험을 한쪽으로 치우치게 했다.
- **pend 외삽 이득(0.18)은 다양성만 쓰는 정책도 얻었다(0.19).** 이 이득은 상태 공간을 더 넓게 덮은 효과이고, KFV에만 있는 효과가 아니다. 다양성 정책은 이후 학습에서 2.3배 나빴고(kfv_op / diverse 0.43), KFV는 그렇지 않았다.
- Yoked 분리(KCon / KCy): pend에서 kfv_op만 0.53으로 상호작용 이득이 있었다 (5 root, 미결).

**E3b** 조건부 법칙 (3 세계 × 8 root × 5 정책, 120 job). 정답 조건 집합 비율:

| 정책 | conserve | condconserve | nonconserve |
|---|---|---|---|
| uniform | 0.75 | 0.375 | 1.0 |
| r005_active | 0.75 | 0.25 | 1.0 |
| hcd_law (R006) | 0.625 | 0.25 | 1.0 |
| kfv_joint | 0.5 | 0.375 | 1.0 |
| diverse_law | 0.75 | 0.125 | 1.0 |

- 가설 단위를 행동 집합으로 바꾸자 조건부 법칙에서 R005·R006 질문(0.25)보다 나아졌다(0.375). 그러나 균등 정책과 같고, 공통 법칙에서는 나빠졌다 (0.5). **지지되지 않음.**
- 8 에피소드라는 짧은 예산에서는 질문 순서보다 표본 수가 판정을 좌우했다.

## R7-E4 재귀 가설 생성 (3 세계 × 8 root × 6 생성기, 144 job, 수동 64 에피소드)

같은 선별(FWL)·원장, 회차당 같은 선별 예산 30. 비 = 생성기 / knowledge (비 < 1이면 앞 생성기가 낫다).

| 세계 | 비교 | NMSE@64 | 전향 |
|---|---|---|---|
| chain | enum / knowledge | 0.77 [0.32, 1.87] UNRESOLVED (6/8) | 0.97 NONINFERIOR |
| chain | random / knowledge | 0.81 [0.25, 2.63] UNRESOLVED | 1.01 NONINFERIOR |
| chain | enum_resid / knowledge | 0.72 [0.31, 1.65] UNRESOLVED (6/8) | 1.01 |
| chain | knowledge_resid / knowledge | 0.70 [0.41, 1.19] UNRESOLVED (6/8) | 1.01 NONINFERIOR |
| chain | knowledge_d2 / knowledge | 1.02 [0.98, 1.06] NONINFERIOR | 1.00 |
| memsq | enum / knowledge | 1.12 [0.74, 1.70] UNRESOLVED | 1.03 |
| memsq | random / knowledge | 1.17 [0.79, 1.73] UNRESOLVED | 1.00 NONINFERIOR |
| memsq | enum_resid / knowledge | 1.25 [0.94, 1.67] UNRESOLVED | 0.98 |
| memsq | knowledge_d2 / knowledge | 1.00 [0.86, 1.16] UNRESOLVED | 1.00 NONINFERIOR |
| poly (대조) | enum / knowledge | 1.00 NONINFERIOR | 1.00 |
| poly (대조) | random / knowledge | 1.55 [0.94, 2.56] UNRESOLVED | **1.21 INFERIOR** |

형성 (8 생애 평균; 생성 구조 일치는 EVALUATOR_ONLY):

| 세계 | 생성기 | 입장 | 최대 깊이 | 최대 세대 | 선별 후보 | 깊이 ≥ 3 생애 | 생성 구조 1세대 형성 (첫 입장 ep) | 2세대 | job 시간(초) |
|---|---|---|---|---|---|---|---|---|---|
| chain | enum | 4.1 | 2.0 | — | 450 | 0 | 3/8 (15.7) | 0 | 196 |
| chain | random | 4.9 | 3.6 | — | 450 | 7 | 0/8 | 0 | 306 |
| chain | enum_resid | 4.3 | 2.0 | — | 450 | 0 | **6/8 (14.0)** | 0 | 213 |
| chain | knowledge | 4.8 | 1.9 | 0.88 | 424 | 1 | 1/8 (19) | 0 | 178 |
| chain | knowledge_resid | 4.8 | 2.1 | 1.13 | 432 | 1 | 1/8 (19) | 0 | 166 |
| chain | knowledge_d2 | 4.6 | 1.75 | 0.75 | 408 | 0 | 1/8 (19) | 0 | 168 |
| memsq | enum | 6.4 | 3.0 | — | 450 | 8 | — | — | 312 |
| memsq | random | 6.1 | 4.0 | — | 450 | 8 | — | — | 354 |
| memsq | knowledge | 5.3 | 2.5 | 1.5 | **185** | 3 | — | — | 291 |
| poly | knowledge | 1.1 | 1.0 | 0 | 208 | 0 | — | — | 47 |

- **H7-16 미결.** 같은 예산에서 knowledge 생성기가 leaf 기반(enum, random, enum_resid)보다 낫다는 증거는 없다.
  - chain에서는 방향이 오히려 반대다 (0.72–0.81, 모두 구간이 1을 포함).
  - memsq에서는 knowledge 쪽 방향이다 (1.12–1.25, 미결).
- **수동 경험에서 재귀 형성은 드물다.** knowledge 생성기는 chain에서 1세대 생성 구조를 1/8 생애에서만 입장시켰다.
  - 잔차 순위로 고른 leaf 후보(enum_resid)는 6/8이었다.
  - 이것은 E7과 일치한다 (passive_human 1/8 vs kfv_learned 5/8): **사슬을 만든 것은 생성기가 아니라 경험 선택이었다.**
- **깊이 2 제한(knowledge_d2)은 차이가 없다 (H7-17, 1.00–1.02).** 수동 64 에피소드에서는 깊이 3 이상이 거의 입장하지 않으므로, 제한이 작동할 기회가 없었다.
- **비용.** knowledge 생성기는 같은 예산에서 더 적은 후보를 낸다 (memsq 185 vs 450, 생성할 것이 없으면 예산을 쓰지 않음).
  - job 시간은 leaf 생성기와 비슷하거나 짧다 (D7-12 지연 열거 이후 enum 196–312초; 교체 전 2,849초).
  - random은 깊은 나무(깊이 ≥ 3 생애 7–8/8)를 입장시키지만 poly에서 전향 손실이 21% 나쁘다 (INFERIOR): 깊이 자체는 이득이 아니다.

## R7-E5 지식의 추상화와 생애 간 전이 (생애선 8 × 4 변형, 32 job)

생애선 = chain 생애 4개 (생애 1–3은 관측 슬롯을 순열) + 무관한 탐침 생애 (Lin4). 비 = 변형 / fresh, 전이 생애 1–3 기준.

| 비교 | NMSE@16 | NMSE@48 | 전향 |
|---|---|---|---|
| template / fresh (R006식, 같은 슬롯 그대로) | 0.95 [0.73, 1.24] | 1.15 [0.95, 1.39] | 0.98 NONINFERIOR |
| **abstract / fresh** (변수 역할 추상 도식) | 0.70 [0.49, 1.00] NONINFERIOR (7/8) | **0.57 [0.37, 0.88] SUPPORT (7/8)** | **0.94 [0.88, 1.00] SUPERIOR_SMALL** |
| abstract_lineage / fresh (형성 순서 재사용) | 0.82 [0.56, 1.19] | 0.85 [0.53, 1.38] | 0.96 NONINFERIOR |

| 변형 | 생애당 입장 | 그중 재사용 도식에서 온 것 |
|---|---|---|
| fresh | 4.2 | 0 |
| template | 4.0 | 0.63 |
| abstract | 4.0 | 1.67 |
| abstract_lineage | 4.4 | 1.71 |

탐침 생애 (Lin4, 비선형 구조 없음): 세 변형 모두 fresh와 동일 (1.00, 입장 0). 음의 전이 없음 (H7-20 NONINFERIOR).

- **추상 도식은 전이한다.** 변수 순열 뒤에도 Core가 자신의 선별·원장으로 결속을 찾아, 이전 생애의 지식을 다시 입장시켰다 (생애당 1.7개).
  - 오차는 0.57배다 (SUPPORT).
  - 같은 슬롯에 그대로 다시 제안하는 R006식 template은 순열 앞에서 쓸모가 없다 (0.63개 재입장, 오차 차이 없음).
- **형성 순서까지 재사용(abstract_lineage)하면 오히려 덜 좋다** (0.85, 미결).
  - 부모 도식이 먼저 입장해야 자식을 제안하는 게이트가 재사용을 늦춘다.
  - "지식이 어떻게 형성되었는가"의 재사용은 이 규모에서 이득이 없다.
- H7-19 판정은 등록 지표(NMSE@16, 전향)로 NONINFERIOR / SUPERIOR_SMALL이다. 48 에피소드 시점의 SUPPORT는 보조 지표다.

## R7-E6 부모 지식의 독립 효과 (chain × 8 root × 5 부모 조건, 40 job)

| 부모 조건 | NMSE@64 비 (vs all) | 판정 | 평균 최대 세대 | 깊이 ≥ 3 입장 생애 |
|---|---|---|---|---|
| none (부모 없음) | 1.44 [1.03, 2.01] | INFERIOR | 0 | 0 / 8 |
| half | 1.04 | UNRESOLVED | 0.88 | 2 / 8 |
| wrongbind (모양 같고 변수 틀림) | 0.81 [0.43, 1.53] | UNRESOLVED | 0.88 | 3 / 8 |
| random_deep (같은 깊이 무작위) | 0.91 [0.53, 1.57] | UNRESOLVED | 1.0 | 3 / 8 |

- **나무 위에 나무를 짓는 것은 돕지만(부모 없음은 1.44배 나쁨), 그 이득은 입장된 지식의 *내용*에서 오지 않았다.** 틀린 변수에 묶은 같은 모양의 부모나 무작위 깊은 나무도 비슷하거나 더 나았다.
- 이 세계·예산에서 지식 경로의 가치는 "깊은 조합 공간에 들어가는 문"이다. 특정 지식이 다음 지식을 낳는다는 주장은 지지되지 않았다.
- 전향 손실은 모든 조건에서 비열등이다 (0.99–1.03).

## R7-E7 통합 순환 (chain, 행동 선택 가능, 8 root × 5 변형, 40 job)

| 비교 | NMSE@64 | 이후 학습 뒤 NMSE | 이후 전향 |
|---|---|---|---|
| kfv_learned / passive_human | 0.48 [0.22, 1.01] NONINFERIOR | **0.38 [0.21, 0.69] SUPPORT** | 1.04 |
| kfv_human / passive_human | 0.61 | 0.52 | 1.10 |
| passive_learned / passive_human | 1.07 | 1.08 | 1.00 NONINFERIOR |
| kfv_learned / kfv_human | 0.78 | 0.73 | 0.95 NONINFERIOR |
| kfv_learned / diverse_learned | 0.44 | 0.51 | 0.80 |

형성 (8 생애 평균):

| 변형 | 최대 깊이 | 최대 세대 | 입장 수 | 생성 구조 형성 1세대 / 2세대 (EVALUATOR_ONLY, 첫 입장 ep) |
|---|---|---|---|---|
| passive_human | 2.25 | 1.25 | 5.0 | 1 / 1 (15; 19) |
| passive_learned | 2.0 | 1.0 | 5.0 | 2 / 1 (15, 33; 19) |
| kfv_human | 2.63 | 1.63 | 6.75 | 2 / 2 (22, 38; 27, 49) |
| kfv_learned | **3.0** | **2.0** | 6.5 | **5 / 3** (22, 35, 38, 40, 57; 27, 50, 55) |
| diverse_learned | 2.38 | 1.38 | 6.1 | 1 / 0 (51) |

3세대 생성 구조 mem(h1·x)는 어느 변형에서도 형성되지 않았다.

- **경험을 스스로 고르는 순환(KFV 탐구)이 지식 형성을 앞당기고 깊게 했다.** 1세대 생성 구조 5/8, 그것을 부모로 지은 2세대 생성 구조 3/8을 얻었고, 평가 오차는 0.38배였다.
- 이 이득은 다양성 정책에서는 나타나지 않았다.
- **학습된 제안기만으로는 효과가 없다** (1.07). KFV와 함께 쓸 때 0.73–0.78로 방향은 좋지만 미결이다. 지식이 학습 기제를 바꾸는 경로는 이 규모에서 입증되지 않았다.

## R7-GC 공식형 환경 교차 확인 (OMEGA v4.2 packet, 6 계열 × 8 root, 48 job)

- 읽기 전용 복사본, 새 DEV root 958201–958208.
- Core는 고정된 packet 행을 받을 뿐 행동을 고르지 않는다. **따라서 능동 탐구 주장은 없다.**
- 기준 `learned`는 R005 G-C 어댑터의 원장 선택이다 (모든 계열에서 Compact를 고름 = KC_ledger와 동일).
- 위험(risk)은 새 packet 24개, pair_risk는 정확한 별칭 packet 32개에서 쟀다. 모두 EVALUATOR_ONLY.

**KCD 나무 좌표 vs OMEGA Compact (risk 비, KCD / learned):**

| 계열 | KCD_knowledge | KCD_enum | KCD_random | KCD_knowledge_wide | KCD_enum_wide | KC_AF_L | full_prefix |
|---|---|---|---|---|---|---|---|
| markov | 1.58 INF | 1.43 | 1.29 | 1.41 INF | 1.33 INF | 2.19 INF | 1.35 INF |
| short | 0.93 | 1.30 | 1.42 INF | **0.82 [0.63, 1.08] NONINF (6/8)** | 0.96 | 2.36 INF | 1.49 INF |
| delay | 13.4 INF | 23.5 INF | 15.1 INF | 12.8 INF | 14.2 INF | 1.60 INF | 1.25 |
| integrator | 2.95 INF | 6.56 INF | 4.26 INF | 1.39 [0.97, 1.98] | 4.18 INF | 2.71 INF | 1.15 |
| variable | 4.62 INF | 12.6 INF | 4.41 INF | 4.45 INF | 4.30 INF | 2.10 INF | 1.14 |
| impossible | 1.07 | 1.53 | 1.11 | 1.44 | 1.54 | 2.11 INF | 1.67 INF |

**knowledge vs enum 생성기 (같은 예산 150, risk 비):**

| 계열 | knowledge / enum | knowledge_wide / enum_wide | 최대 세대 (knowledge) |
|---|---|---|---|
| markov | 1.11 | 1.06 | 1.13 |
| short | 0.72 (pair 0.69 SUPPORT) | 0.86 | 1.0 |
| delay | **0.57 [0.33, 0.99] SUPPORT (8/8)** | 0.90 | 1.0 |
| integrator | **0.45 [0.32, 0.64] SUPPORT (8/8)** | **0.33 [0.13, 0.85] SUPPORT** | 1.75 |
| variable | **0.37 [0.20, 0.66] SUPPORT (8/8)** | 1.04 | 1.38 |
| impossible | 0.70 | 0.93 | 1.75 |

- **R005 복제.** 새 root에서도 KC_AF / KC_AF_L / window32는 Compact보다 나쁘고, 원장은 Compact를 골랐다. R005 G-C 결론이 그대로 재현됐다.
- **KC-LOOM-D 나무 좌표는 OMEGA Compact를 이기지 못한다.**
  - short에서 wide 극으로 동등 수준(0.82)까지 왔을 뿐이다.
  - delay·integrator·variable에서는 4–24배 나쁘다.
  - 원인: 마지막 행의 나무 값과 ridge 판독은 OMEGA의 지연·적분 기억을 표현하지 못한다 (F-R7-10). 생성기 문제가 아니라 **표현 한계**다.
- **같은 표현 안에서는 재귀 생성기가 leaf 열거보다 낫다** (delay·integrator·variable SUPPORT 8/8).
  - 입장한 나무 위에 짓는 것이, 예산 150으로 8채널 깊이 2를 다 못 덮는 열거보다 좋은 후보를 찾았다.
  - 극 어휘를 넓히면(wide) 이 차이는 integrator에만 남는다.
- **ASTRA K2 / EBOF는 R007에서 실행하지 않았다** (문서화된 한계).
