# NOUS-JEPA R005-01 — KC-LOOM 모델과 통합 계산 원리

연구 ID NOUS-JEPA-FOUNDATION-005 · 2026-11-30 KST · 출처 분류 `EXTERNAL_RESEARCH_AGENT` (구조), `HUMAN_SPECIFIED_PRIOR` (함수족·목적함수족), 학습된 가중치·채택된 좌표·법칙은 `CORE_GENERATED`.
코드: `code/kcloom/` (브랜치 `research/nous-jepa-f005-kc-loom-integration`).

## 1. 하나의 체계: 공통 경험 · 공통 좌표 원장 · 공통 연산자 통계 · 공통 지식 원장

R004에서는 LOOM 체계와 학습 체계가 따로 있었고 최근 자기 자료의 점추정으로 하나를 골랐다. KC-LOOM은 다음 네 가지를 공유한다.

| 공유 대상 | 구현 | 역할 |
|---|---|---|
| 경험 | `KnowledgeCore.eps` (Core가 받은 `(O, A)`만) | 모든 학습·판정·질문의 유일한 자료 |
| 좌표 | $\Psi_t=[1,\;x_t,\;L_t,\;z_t,\;h_t]$ | 문법 지식 $L$, 학습 비선형 $z$, 재귀 $h$를 한 벡터에 |
| 연산자 | `OperatorStats` (행동별 $G_a,B_a,S_a,n_a$) | 닫힌형 행동 연산자, 사후 공분산, Info 질문, 증거 |
| 지식 원장 | `Ledger` (SHADOW/DEFER/LIVE/CERTIFIED/RETIRED) | 문법 좌표, 재사용 후보, 판독 전문가, 좌표 공급자, 법칙의 입장·보류·폐기 |

## 2. 좌표

- $x_t$: Core 통계로 표준화한 관측. 정규화는 버전으로 관리하고, 바뀌면 연산자 통계를 재구성한다.
- $L_t$ (문법 지식, `grammar.py`): LOOM 함수족 `prod(i,j)`, `tanh(w,b)`, `gate(i,c,j)`와 OMEGA RPI의 감쇠 상태 `mem(λ,i)`: $m_t=\lambda m_{t-1}+(1-\lambda)x_{i,t}$, 행동 적분기 `amem(λ,b)`: $m_t=\lambda m_{t-1}+[a_{t-1}=b]$, 지연 곱 `lagprod(i,j)`. λ 메뉴는 RPI 극점 {0.45, 0.78, 0.91, 0.97}.
- $z_t=\mathrm{MLP}_\theta(x_t)$ (Markov 인코더, 8차원).
- $h_t$ (재귀, 16차원). 경쟁 후보:
  - `af` (R005 v1): $h_{t+1}=\tanh(h_tA_{a_t}+x_{t+1}U+c_{a_t})$ — 행동별 전이 행렬.
  - `afl` (P1 후보): $h_{t+1}=h_t+\sigma(\ell)\odot(\tanh(h_tA_{a_t}+x_{t+1}U+c_{a_t})-h_t)$ — RPI 유형 시간 척도.
  - `gru`: GRU$(h_t,[x_{t+1},e(a_t)])$ (R004 J와 같은 계열).

## 3. 연산자: OperatorStats (ASTRA A-2/A-3 대수)

$$K_a=(G_a+R)^{-1}(B_a+RK^0_a),\qquad \mathrm{Cov}(K_a[:,j])=s^2_{aj}(G_a+R)^{-1},\qquad I_a(\psi)=\psi^\top(G_a+R)^{-1}\psi .$$

- 온라인 RLS(Sherman–Morrison)와 배치 해의 차이 3.9×10⁻¹¹ (고정 사전 정밀도, P0 C1).
- R004의 자료 비례 능선 $\rho n_aD$는 $n_a$에 따라 벌점이 바뀌므로 rank-1 갱신이 정확하지 않다 → 배치 경로 `K_scaled`로만 사용하고 명시했다.
- 좌표가 바뀌면 이전 통계를 자동 재사용하지 않는다: (i) 알려진 가역 선형 변환 $\psi'=\psi T$이면 정확 변환 $G'=T^\top GT$, $B'=T^\top B$, $R'=T^\top RT$ (차이 5.8×10⁻¹⁶), (ii) 그 밖에는 Core 경험의 재생으로 재구성(`_rebuild_stats`, 버전 기록).
- 학습 중에는 같은 닫힌형 해를 미분 가능하게 풀어(`cf_solve_torch`) 좌표 학습의 손실 안에 둔다 (R004 cf 헤드).
- G-C1: OMEGA v4.2의 `ridge(x, y, .3)`와 OperatorStats(모든 좌표 사전 정밀도 0.3)의 해가 48/48 root에서 정확히 같다 (최대 상대차 0.0).

## 4. 지식 원장과 전향 신용 (ASTRA NSKE × OMEGA O-3/O-11)

문법 후보는 1단계 FWL 잔차 선별로 SHADOW가 된다. 입장은 **탄생 이후 자료의 전향(prequential) 신용**으로만 한다:

$$d_e=\log\frac{\mathrm{err}^{(e)}_{\text{without}}}{\mathrm{err}^{(e)}_{\text{with}}},\qquad e>\text{born},$$

여기서 $\mathrm{err}^{(e)}$는 에피소드 $e$ 이전의 모든 에피소드로 적합한 연산자(누적 OperatorStats)로 낸 $H=10$단계 relift 오차다 (사용 지평 = 입장 지평). 같은 결과를 공유하는 짝 비교이므로 잡음이 상쇄된다 (NSKE의 상대 신용).

| 상태 | 조건 |
|---|---|
| SHADOW | 탄생 이후 단위 < 3 (증거 부족, 거부가 아님) |
| DEFER | 신용 구간이 실용 여유 0.01을 포함 |
| LIVE | 구간 하한 > 0.01 (기능적 활용 승인) |
| CERTIFIED | LIVE 이후 다른 증거 묶음에서 다시 하한 > 0.01 |
| RETIRED | 상한 < 0 (`HARMFUL`, 반례) 또는 n ≥ 16에서 상한 < 0.01 (`NO_EFFECT`) |
| LIVE → DEFER | 이후 자료에서 평균 신용 < 0 (`LOST_SUPPORT`, 적용 범위 축소) |

상대 신용은 비교 대상과 자료 분포에 대한 것이며 절대 타당성이나 법칙의 진실성을 뜻하지 않는다.

## 5. 지식 조건 학습과 선택적 사용

학습 좌표 $z,h$는 LIVE 문법 좌표를 고정 입력으로 두고 학습한다 (F1). 손실:

$$\mathcal L=\frac1H\sum_{j=1}^{H}\|\hat x^{\text{full}}_{t+j}-x_{t+j}\|^2+\lambda_{\text{ind}}\frac1H\sum_j\|\hat x^{\text{ind}}_{t+j}-x_{t+j}\|^2,$$

full 판독은 $\Psi$ 전체, ind 판독은 $L$을 뺀 좌표 (같은 모델 안의 독립 학습기). 두 번째 항은 지식을 끈 상태에서도 학습 좌표가 쓸모 있게 하는 선택적 상태 분리다.

예측 시 지식 사용 방식 세 가지를 시험했다.

1. **v1 게이트 (`gated`)**: 판독별 예측분산 비 $f=\log(v_{\text{ind}}/v_{\text{full}})$에 대한 로지스틱 $w=\sigma(\alpha f+\beta)$, $(\alpha,\beta)$는 Core 보류 자료의 1단계 오차 비교로 적합(단조 제약 $\alpha\ge0$). 롤아웃 단계마다 $\Delta x=w\Delta x^{\text{full}}+(1-w)\Delta x^{\text{ind}}$.
2. **증거 가중 (`bma`, P1)**: 전문가 {full, ind, cf(지식만)}에 대해 행동별 가우스 주변우도로 $\pi_k(a)\propto e^{\log Z_k(a)}$ (ASTRA A-3), 단계별 가중 $w_k\propto\pi_k(a)/v_k(\psi,a)$.
3. **원장 선택 (`sel`, KC v2)**: 학습 분할에서 전문가를 다시 적합하고 보류 에피소드의 H단계 오차로 짝 신용 $d_e=\log(\mathrm{err}_{\text{full}}/\mathrm{err}_k)$를 계산, 대안이 LIVE일 때만 현직(full)을 교체. 단계별 전환은 없다.

## 6. 자율 경험 획득 (OMEGA O-13 × 지식 상태)

행동 선택 `inquiry.py`. 실험 = 짧은 행동열(반복 1/3/5, 교대). 점수:

- Q-ID: 예측 궤적을 따라 $\overline{\psi^\top(G_a+R)^{-1}\psi}$ (연산자 식별).
- Q-DISC: 열린 SHADOW/DEFER 문법 후보마다 그 후보를 넣은 연산자와 현재 연산자의 1단계 예측 차이 / 예측분산 (경쟁 가설 구별).
- Q-SCOPE: 계획이 LIVE 좌표를 기록된 지지 범위 밖으로 얼마나 미는지 (상한 1로 잘라 발산 추구를 막음; 적용 범위 탐색).
- 점수 = z-정규화 합 (원장에 열린 항목이 있을 때만 DISC, LIVE 지식이 있을 때만 SCOPE). ε = 0.15 무작위 혼합.
- 결손 감시 (OMEGA O-12): $s_t=\|x_{t+1}-\hat x_{t+1}\|^2/\hat v$, 단측 CUSUM(k=2, h=8) 경보가 나면 에피소드 끝에 문법 라운드를 연다.

## 7. 법칙 (LawCore, `laws.py`)

- 후보: 사전 $\phi=[x,\;x\otimes x]$ (+ 좌표별 1차원 tanh 기저: Core 자료 분위수에 매듭) 위의 $q=\phi^\top w$. 행동 부분집합 $S$마다 일반화 고유값 문제 $C^S_{\Delta\phi}w=\lambda C_\phi w$.
- **정확/근사 구분 (새 원리)**: $\rho=\mathrm{Var}(q_{t+2}-q_t)/\mathrm{Var}(q_{t+1}-q_t)$. 정확한 불변량 + 독립 관측 잡음이면 둘 다 $2\sigma_q^2$라 $\rho\approx1$, 근사 불변량은 오차가 누적돼 $\rho>1$. 에피소드 부트스트랩 구간으로 EXACT(상한 < 1.35) / APPROX(하한 > 1.35) / DEFER.
- 조건부 법칙: 가장 큰 EXACT 조건 집합 $S^*$. $|S^*|\le1$이면 "여러 행동에 공통인 법칙 없음".
- 수정: 증거가 늘 때마다 $(w,S^*)$를 다시 도출, $S^*$ 변화를 COUNTEREXAMPLE / SCOPE_EXPANSION으로 기록.
- 질문: 열린(DEFER) 가설이 있으면 그 조건 집합 안의 연속 행동으로 lag 검정에 필요한 증거를 모으고, 가끔 밖을 시험한다.
- 사용: 롤아웃에서 $S^*$ 행동 뒤 법칙 수준집합으로 한 번의 뉴턴 사영; Core 보류 자료에서 이득이 있을 때만 채택.

## 8. 강한 기준선

ESN-400, LOOM_full (R003 코드 그대로 import), GRU 세계 모델 (은닉 32, R004 B-3 포팅), J (R004 NousH-J 계열: $z$ + GRU $h$ + 닫힌형 판독, torch 포팅. R004의 linear/relift 이중 전개 대신 relift만 사용 — 비트 동일 재현이 아님). 모든 경사 모델은 순환당 1,500단계로 같은 예산.
