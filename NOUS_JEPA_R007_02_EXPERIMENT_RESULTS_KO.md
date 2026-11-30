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

## R7-E4 재귀 가설 생성 — (대기열 실행 중, 결과 추가 예정)

## R7-E5 지식의 추상화와 생애 간 전이 — (대기열 실행 중, 결과 추가 예정)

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

## R7-GC 공식형 환경 교차 확인 (OMEGA v4.2 packet) — (대기열 실행 중, 결과 추가 예정)
