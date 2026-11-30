# NOUS-ARCH-PR001-04 — 차세대 아키텍처 설계: NOUS-QPA (Quotient · Predictive-state · Algebraic-prior)

연구 ID NOUS-JEPA-ARCHITECTURE-PRERESEARCH-001 · 2026-11-30 · 출처 분류 `EXTERNAL_RESEARCH_AGENT` · 설계 후보 (구현·학습 미실행, R009 아님)

수학적 근거는 문서 03. 명제 번호(P1–P6)는 그 문서를 가리킨다.

---

## 1. 설계 목표와 핵심 결정

**이 구조가 해결하려는 근본 문제 다섯 가지**

1. 지식 내용이 다음 지식에 영향을 주지 못했다 (NOUS R007 E6, R008 E2 중간 자료).
2. 학습 잠재 표현의 정체성이 불안정하다 (JEPA 비식별, ContraMamba CKA·교차 seed).
3. 관측 사전(표현식 문법)이 사람 것이라 표현 한계가 생긴다 (GC, R008 E5).
4. 성장이 넓은 모델에 지고, 동결 지식이 수정을 막는다 (OMEGA RPI, R001 N7).
5. 지속 학습이 같은 경험의 직접 학습을 넘지 못한다 (N4, ASTRA Q2 D_reset).

**핵심 결정**

| 결정 | 근거 |
|---|---|
| 세계 모델의 중심 대상은 **접지 시험의 예측 함수** $F(h,w)$다. 좌표가 아니다 | P3, P4 |
| 상태는 **예측 상태**: 넓은 이력 특징 은행 → 저계수 사영. 계수는 Hankel 검정으로 성장하고 충분통계에서 재선정한다 | P4, P5 |
| 상태 위 동역학은 **행동별 선형 연산자** (Koopman/PSR 이동). 행동 단어 합성은 연산자 곱이다 | NOUS H-L4, KC v2 |
| 지식은 **사전 성분**이다. 새 맥락의 매개 사전은 지식 항목들과 등방 성분의 혼합이고, 적용성은 증거로 추론한다 | P2, V2 |
| 지식의 **정체성은 시험 서명**, 믿음은 수정 가능한 사후다 | P3, P6, V5 |
| 모든 학습 단계가 닫힌형·충분통계로 가능한 **QPA-0** (gradient 없음)을 먼저 만든다. 학습 인코더(QPA-1)는 별도 승인 후 추가한다 | 지시서 §9 |

JEPA에서는 "학습된 표현으로 예측 상태를 만든다"를, Koopman에서는 "상태 위의 선형 행동 연산자와 합성"을 가져온다. 둘 다의 원형 중 일부는 지운다 (§8).

---

## 2. 전체 구조와 정보 흐름

```
 관측 o_t ─► Φ (고정 접지 척도)  ─────────────────────────────────────────┐
 행동 a_t ─┐                                                              │ 접지 시험 Y_t = {ψ(o_{t+|w|}) | w}
           ▼                                                              ▼
 ┌──────────────────────── L1 이력 특징 은행 r_t (넓게, 처음부터) ───────────────────────────┐
 │ 다중 시간척도 감쇠 (OMEGA RPI 메뉴) · 지연 · 무작위 저장소 (ESN) · 행동 적분             │
 │ · 지식 항목의 컴파일 예측 (ASTRA EBOF형)  · [QPA-1] 학습 인코더 e_θ(h)                   │
 └───────────────────────────────┬─────────────────────────────────────────────────────────┘
                                 │ 충분통계 S_c = (Σ_rr, Σ_rY, Σ_YY, Σ_rA, …) per 맥락 c
                                 ▼
 L2 예측 상태 z_t = U_cᵀ(r_t − μ_c)  ◄── 축소 계수 회귀 (미래 행동 FWL 제거) + Hankel 계수 검정 (P5)
                                 │
 L3 연산자  z_{t+1} = M_{c,a} z_t + b_{c,a},  ŷ = C_c z  ◄── 닫힌형 사후 (사전 = L5)
                                 │  단어 w의 예측 = C M_{w_j}…M_{w_1} z  (합성)
                                 ▼
 L4 지식 저장소 K: 항목 k = ⟨서명 σ_k, 매개 θ_k, 통계 S_k, 범위, 사전 연결 π_k, 계보, 원장⟩
                                 │
 L5 위계 사전: p(θ_c) = Σ_k ρ_{c,k} N(θ_c; T_{c←k}θ_k, Λ_k) + ρ_{c,∅} N(0, λ_0 I)
     적용성 ρ 는 맥락·행동별 묶음 증거로 추론 (Q형, V2) ─► L6 원장 (NSKE 3상태 + e-process)
                                 │
 L7 지식 형성 연산 (사전 후보를 만든다):
     잔차 항목 (부모 + Δ) · 공통 원리 (결합 계수 검정) · 도식 (군 불변 서명) · [실험] 텐서곱
                                 │
 L8 탐구: 몫공간 시험 분산 감소 (KFV-TRQ) + 적용성 판별 − 비용, 기록 propensity
 L9 맥락: 적용성 사후 = 맥락 추론 (법칙 조건 필터, ASTRA K2 원리) · 열기 · 재활성화 · 연속 혼합
 L10 수정·예산: 하향 갱신, DAG 순서 재사전화 (P6) · 기억/계산/경험 회계 (N4 예산 곡선)
```

---

## 3. 수학적 정의

### 3.1 접지 시험 (L0)

- $\Phi$: 표준화한 관측 성분 (생애 초기 통계로 고정, 이후 불변).
- 시험 단어 집합 $\mathcal W$: 길이 1–2의 모든 단어 + 길이 $\le H$의 무작위 표본 단어. 시험 벡터 $Y_t\in\mathbb R^{d_Y}$, $d_Y=p\cdot|\mathcal W|$.
- 실제 행동열이 단어 $w$와 다르면 그 블록은 결측이다. 대신 L3 연산자 모형으로 다단계를 학습한다 (아래). L2의 상태 추정에는 1단계 + 실현된 미래 행동 FWL 제거 방식을 쓴다 (V4와 같음).

### 3.2 이력 특징 은행 (L1)

$$
r_t=\big[\underbrace{m^{(\rho)}_t}_{\rho\in\{.45,.78,.91,.97,.993\}},\ \underbrace{u_{t-\ell}}_{\ell=0..L},\ \underbrace{\tanh(W_{\rm res}s_{t-1}+W_{\rm in}u_t)}_{\text{저장소}},\ \underbrace{\hat F_k(h_t)}_{k\in K_{\rm LIVE}},\ [e_\theta(h_t)]\right],
\qquad u_t=[\Phi(o_t),\mathrm{onehot}(a_{t-1})].
$$

- 모든 성분은 이력의 결정적 함수이고 인과적이다.
- 감쇠 메뉴는 OMEGA v4.2, 지연·창은 R008 시간 범함수, 저장소는 R003–R006의 ESN 기준선 강점을 가져온다.
- 은행은 처음부터 넓다 (P5: 성장 대상은 입력이 아니라 계수).

### 3.3 예측 상태 (L2)

맥락 $c$의 충분통계에서 미래 행동 $A^{+}_t$를 FWL로 제거한 뒤 다음 SVD를 계산한다.

$$\tilde\Sigma_{rr}^{-1/2}\,\tilde\Sigma_{rY}\,\tilde\Sigma_{YY}^{-1/2}=U\,S\,V^\top$$

- $z_t=U_{:k}^\top\tilde\Sigma_{rr}^{-1/2}(r_t-\mu_c)$.
- **계수 $k_c$**: 원형 이동 영분포 대비 순차 검정 (V4) + 보류 전향 부호 길이 비교. 통합 시점마다 다시 계산한다 (재선정, 동결 없음).

### 3.4 연산자 (L3)

$$z_{t+1}=M_{c,a}z_t+b_{c,a}+\xi_t,\qquad \Phi(o_t)=C_cz_t+d_c+\epsilon_t$$

- 행별 베이즈 선형 회귀이고 사전은 L5다.
- 단어 $w$의 예측은 $C_c M_{c,w_j}\cdots M_{c,w_1}z_t$다.
- 편향 경험에서 미경험 행동열 합성 (NOUS H-L4, KC v2의 핵심 이득)을 그대로 보존한다.

**선택적 재lift (비선형 세계).** 예측된 $\Phi(o)$로 $r$을 다시 계산하는 relift 전개를 연산자 전개와 함께 두고, 전향 손실로 고른다 (R004: relift가 학습 분포에서 우세; R005 E6 이후의 select/mix 방식).

### 3.5 지식 항목 (L4)

QPA-0에서는 은행 $r$과 시험 $Y$가 모두 고정 좌표다. 그래서 지식 항목의 **내용을 좌표 없는 형태**로 저장할 수 있다.

$$B_k=\Sigma_{rr}^{-1}\Sigma_{rY}\big|_{\text{rank }k_k}\quad(\text{이력 특징} \to \text{시험 예측의 저계수 사상}),\qquad \sigma_k=\{\,r_h^\top B_k\,\}_{h\in\mathcal H_W}.$$

- 차트 $(U_k,M_k,C_k)$의 $GL$ 자유도는 $B_k$에서 사라진다 (P3의 몫공간 자동 구현).
- QPA-1에서 학습 인코더가 바뀌면 $r$이 바뀐다. 그때는 목격 집합 $\mathcal H_W$의 서명을 맞추는 최소제곱으로 차트를 수송한다 (V3: 정확; Procrustes는 비직교에서 실패).

**항목 필드:** `sig`, `B` (또는 저계수 인자), `stats` (선택: 압축), `scope` (은행 공간의 지지 요약: 평균·공분산), `prior_link` (부모 id, 변환), `lineage`, `ledger` (상태, 신용, e-값), `revision`.

### 3.6 위계 사전과 적용성 (L5, L6)

맥락 $c$·행동 $a$ 묶음의 매개 $\theta_{c,a}$ (연산자 행 또는 $B$ 블록)에 대해 다음과 같이 둔다.

$$
p(\theta_{c,a})=\sum_{k\in K_{\rm LIVE}}\rho_{c,a,k}\,\mathcal N\!\big(\theta_{c,a};\,\theta_{k,a},\ \tfrac{\sigma^2}{\tau_k}I\big)+\rho_{c,a,\varnothing}\,\mathcal N\!\big(\theta_{c,a};\,0,\ \tfrac{\sigma^2}{\tau_0}I\big).
$$

- **적용성 사후**는 $\rho_{c,a,k}\propto\rho^{0}_{k}\cdot\prod_{\text{출력}}p(D_{c,a}\mid\text{성분 }k)$로, 출력 묶음 증거(V2 Q형)를 쓴다.
- $\tau_k$는 성분별 증거 최대화로 정한다.
- **원장**: ACCEPT ($\log BF_{k:\varnothing}>\log 20$), REJECT ($<-\log 20$), DEFER (그 사이). 다중 항목 비교에는 $\alpha_i=6\alpha/(\pi^2i^2)$ 배당 e-process를 쓴다 (R001 O-2 수정, HQ-2).
- **초매개 $\eta$** ($\rho^0$ 기저율, $\tau_0$, 계수 벌점)는 생애 전체 맥락의 경험 베이즈로 갱신한다. 이것이 학습 규칙의 변화다 (문서 03 §8).

### 3.7 지식 형성 연산 (L7) — 지식 내용이 다음 지식의 사전을 정한다

| 연산 | 정의 | 새 지식의 내용 의존 |
|---|---|---|
| **잔차 항목 (refine)** | 맥락 $c$가 항목 $k$를 ACCEPT했지만 사후가 저계수 편차 $\Delta=\theta_c-\theta_k$를 보이면 자식 $k'=k\oplus\Delta$를 만든다 (사전 연결 $\pi_{k'}=k$) | 자식의 사전 평균이 부모 내용 + Δ → 부모 수정 시 자식도 재계산 (P6) |
| **공통 원리 (merge)** | 두 항목의 결합 시험 행렬 $[B_{k_1};B_{k_2}]$에 계수 검정을 한다. $\mathrm{rank}=\max(r_1,r_2)$이고 이동 구조(연장 Hankel)도 같은 계수면 공유 상태 $U$ + 맥락별 연산자를 가진 추상 항목을 만든다. 계수가 늘면 **거짓 공통 원리로 기각**한다 | 공통 부분공간이 다음 맥락의 사전 (OMEGA v3.3 공유 부분공간 .0817 → .0119의 일반화) |
| **도식 (abstract)** | 변수 순열군 $G$에 대해 서명이 불변인 형태로 저장한다 (항목 / $G$). 새 맥락에서 결속 $g$를 증거로 찾는다 | R007 E5 추상 도식의 사전형 일반화 |
| **[실험] 텐서곱 (factor)** | 결정적 요인 계에서 $K_a(fg)=(K_af)(K_ag)$ → 잠재 상태의 곱 사전 $M\otimes M'$ | HQ-6 (V2a에서 relift 세계에서는 불필요함을 확인) |
| **필터 증강** | 지연·적분 상태는 정의상 알려진 동역학 → 사전이 정확 | R008 시간 범함수의 사전형 |

모든 연산은 **사전 후보**를 만든다. 입장은 L6 원장이 생성 이후 자료(그림자 입장, OMEGA O-11 교훈)로만 판정한다.

### 3.8 탐구 (L8)

$$
a^\ast_{t:t+\ell}=\arg\max_{w}\ \underbrace{\mathbb E_{u\sim\mathcal U}\big[\mathrm{tr}\,\mathrm{Var}(\hat Y_u)-\mathrm{tr}\,\mathrm{Var}(\hat Y_u\mid D\cup D_w)\big]}_{\text{KFV-TRQ: 사용 분포의 과제 시험 분산 감소}}+\beta\,\underbrace{\mathbb E\big[|\Delta\log BF_{k_1:k_2}|\big]}_{\text{적용성 판별}}-\text{cost}(w)
$$

- 분산 감소는 연산자 사후의 Woodbury 갱신으로 닫힌형이다 (R007 KFV와 같은 대수).
- 시험 분산을 시험 Jacobian으로 재므로, 비관측 방향의 불확실성은 가치가 0이다 (TRQ).
- $\epsilon$ 비율 무작위화와 propensity 기록 (R001 N8, 효과 신용의 판정 가능성).
- 실험 설계에서는 Yoked 대조가 필수다 (O-7, R006 H6-10).

### 3.9 맥락 (L9)

- 적용성 사후 $\rho_{c,\cdot,\cdot}$가 곧 맥락 추론이다. 법칙에 조건화된 상태 추론이라는 ASTRA Research 005 원리 Π5를 만족한다.
- **열기**: 모든 항목에 대해 $\varnothing$의 베이즈 인자가 크면 새 맥락을 연다 (R005 E6 결손 재시작).
- **재활성화**: 보존된 항목을 다시 ACCEPT한다 (R006 문맥 보존).
- **표류**: 항목 사전의 연속 혼합 ($\rho$를 연속 가중으로) = R007 embed의 사전형.

### 3.10 수정과 예산 (L10)

- 망각은 하향 갱신, 수정은 사전 연결 DAG의 위상 순서 재계산이다 (P6, V5).
- **기억 예산**: 오래된 항목은 $(\Sigma_{rr},\Sigma_{rY})$ 대신 저계수 $B_k$와 대각 정밀도만 남긴다. 이 압축이 N4의 기억–위험 교차점을 실제로 만든다 (HQ-1 시험).
- **회계**: 경험 수, 실측 CPU, 저장 실수 수를 기록하고 $U_{\rm life}$를 예산 곡선 위에서 잰다 (R001 §13.2).

---

## 4. 의사코드

```python
class QPACore:                       # QPA-0: numpy, 닫힌형, gradient 없음
    def __init__(s, bank_cfg, tests_cfg, eta0):
        s.bank  = FeatureBank(bank_cfg)          # 감쇠·지연·저장소·지식 컴파일 예측
        s.tests = GroundedTests(tests_cfg)       # Φ 고정, 단어 집합 W
        s.K     = KnowledgeStore()               # 항목: sig, B, stats, scope, prior_link, ledger
        s.ctx   = ContextManager()               # 적용성 사후 = 맥락 추론
        s.eta   = eta0                           # 초매개 (학습 규칙)

    def step(s, o, a_prev):                      # 매 시점: 예측 → 관측 → 통계
        r = s.bank.update(o, a_prev)
        c = s.ctx.current()
        pred = c.predict_words(r, s.tests.words) # C M_w … M_1 z, 사전 혼합 사후 사용
        s.ledger_score(pred, o)                  # 전향 부호 길이 (관측 전에 기록된 예측)
        c.stats.add(r, s.tests.targets_ready())  # 지연된 시험 목표가 도착하면 rank-1 갱신
        return s.inquiry.choose(c, s.K)          # KFV-TRQ + 적용성 판별, propensity 기록

    def consolidate(s):                          # 에피소드 끝 (또는 결손 경보)
        c = s.ctx.current()
        c.U, c.k = rrr_with_rank_test(c.stats)   # P5: 재선정, 원형 이동 영분포
        for a in actions:                        # L5: 적용성 추론 (출력 묶음 증거)
            comps = [(k, k.theta[a]) for k in s.K.live()] + [(None, zeros)]
            c.rho[a], c.theta[a] = evidence_mixture(c.stats_z[a], comps, s.eta)
        s.ledger.update(c)                       # NSKE 3상태 + e-process 배당
        for op in (refine, merge, abstract):     # L7: 새 사전 후보 → 그림자 입장
            s.K.shadow(op.propose(c, s.K))
        s.K.admit_from_post_birth_evidence()
        s.ctx.maybe_open_or_reactivate(c.rho)    # L9
        s.revise.propagate(s.K)                  # P6: DAG 순서 재사전화
        s.eta = empirical_bayes(s.eta, s.K, s.ctx)   # 학습 규칙 변화
        s.budget.account()
```

---

## 5. 최소 구현 구조 (QPA-0)

| 모듈 | 내용 | 계승 |
|---|---|---|
| `qpa/bank.py` | 감쇠·지연·저장소·컴파일 예측 특징, 온라인 갱신 | OMEGA RPI, R008 시간 범함수, ESN, ASTRA EBOF |
| `qpa/stats.py` | 맥락별 충분통계, add / downdate, 압축 | ASTRA FWL/RLS, NOUS OperatorStats |
| `qpa/state.py` | 미래 행동 FWL + 백색화 SVD, 원형 이동 계수 검정 | 이번 V4 |
| `qpa/operators.py` | 행별 베이즈 회귀, 성분 혼합 증거, 단어 전개, relift 선택 | NOUS 닫힌형, 이번 V2 Q형 |
| `qpa/knowledge.py` | 항목, 서명, 목격 집합, 계보, 원장 (NSKE + e-process) | OMEGA Witness, ASTRA NSKE, NOUS 원장 |
| `qpa/compose.py` | refine / merge (결합 계수 검정) / abstract (순열 서명) | R007 E5, OMEGA v3.3 |
| `qpa/inquiry.py` | KFV-TRQ, 적용성 판별, ε 무작위화·propensity | R007 KFV, R001 N8, OMEGA Info |
| `qpa/context.py` | 적용성 사후 맥락 추론, 열기·재활성화·연속 혼합 | R005 E6, R006, R007 E2b |
| `qpa/revise.py` | DAG 위상 순서 재사전화, 하향 갱신 | 이번 V5 |
| `qpa/core.py` | 단계·통합, 평가자 정보 격리 정적 검사 | R005–R008 관행 |

- 예상 규모: numpy 1,500–2,500줄.
- 기존 `kcloom`/`hcd`/`kcd`/`kcg` 세계·평가기·통계 도구는 그대로 재사용한다. 비교 가능성을 위해서다.

---

## 6. 계산 복잡도

| 항목 | 비용 |
|---|---|
| 은행 갱신 (단계당) | $O(d_r\cdot n_\rho + d_{\rm res}^2)$ |
| 통계 갱신 (단계당) | $O(d_r^2+d_rd_Y)$ |
| 상태 재선정 (통합당) | $O(d_r^3+d_r^2d_Y)$, 영분포 $n_{\rm perm}$배 |
| 적용성 혼합 (통합당) | 항목 $|K|$ × 행동 × 출력: Woodbury 저계수로 $O(|K|\,|A|\,d_z^3)$ |
| 단어 예측 | $O(H\,d_z^2)$ |
| 저장 (항목당) | 압축 $O(d_rk+|A|k^2)$, 원 통계 $O(d_r^2+d_rd_Y)$ |

- 전형값 $d_r=128$, $d_Y=48$, $k\le16$, $|K|\le64$.
- R007 표현식 열거(job당 수백 초)보다 통합당 계산이 작다고 예상한다. 단 영분포 반복이 지배적일 수 있어 P1에서 먼저 잰다.

---

## 7. ASTRA · OMEGA · NOUS · ContraMamba에서 계승하는 원리

| 원리 | 출처 | QPA에서의 위치 |
|---|---|---|
| FWL 잔차화, 2차 정밀도, a=0 중심화 | ASTRA 002 (A-2) | L2 미래 행동 제거, L3 회귀 |
| NIG/증거 기반 모형 비교 | ASTRA (A-3 변형) | L5 적용성 |
| NSKE 3상태, 통제변수 | ASTRA NSKE (A-13) | L6 원장 |
| 컴파일 함수 = 지식 (EBOF, K2 operator kind) | ASTRA R003–R005, Q2 | L1 은행의 컴파일 예측 특징 |
| 법칙 조건 상태 추론 (법칙 맹목 인코더 불가능) | ASTRA R005 (A-9) | L9 적용성 사후 = 맥락 추론 |
| 나이퀴스트 목격 집합 (컴파일 프로브가 지지·대역을 덮을 것) | ASTRA R004 (A-5) | L4 목격 집합 설계 규칙 |
| 스펙트럼 소거 경고 (유효 계수 감시) | ASTRA R003 (A-7) | L2 계수 검정, 학습 인코더 감시 (QPA-1) |
| 재귀 예측 상태, 감쇠 메뉴 | OMEGA v4.2 (O-15) | L1 은행 |
| 상태 제거·교체·정확 복원 | OMEGA v4.2 | L10 개입 검사 (서명 차이) |
| Witness 기능 목격 | OMEGA v2.5 (O-5) | L4 정체성 |
| 공유 부분공간 사전 | OMEGA v3.3 (O-10) | L7 merge |
| 예측 가치 ≠ 학습 가치 | OMEGA v3.2 (O-8) | 원장이 사전으로서의 가치(자식 부호 길이)를 따로 잼 |
| 동결 부모 상쇄 교란 경고 | OMEGA v2.4 (O-4) | 부모 출력 강제 가산 금지 (사전 혼합만) |
| 행동별 함수 객체 = 평탄 행렬 (AFI) | OMEGA v4.1 (O-14) | 항목 B를 평탄 사상으로 저장, 객체성은 출처·수정에만 씀 |
| 결정 관련 질문 (Info) + Yoked | OMEGA v3.9 (O-13) | L8 + 실험 설계 |
| 행동 분해 선형 연산자, 단어 합성 | NOUS R003–R005 | L3 |
| 지식 조건 학습 = FWL 잔차 | NOUS R004 | 은행의 컴파일 예측 특징 + 잔차 학습 |
| 전향 원장, 사용 지평 λ | NOUS R006–R007 | L6 (H 단계 전향 부호 길이) |
| 문맥 보존·재활성화, 매개 embed | NOUS R006–R007 | L9 |
| 추상 도식 | NOUS R007 E5 | L7 abstract |
| KFV | NOUS R007 | L8 (TRQ로 재정의) |
| 인과 역할 ≠ 기하 ≠ 목적 조건 의미 | ContraMamba 논문 | L4 정체성 = 서명 (P3) |
| 평균 손실 개선 ≠ 판단 보존 (G2-P0) | ContraMamba | 평가: 시험별·국면별 위험, 평균만 보지 않음 |
| 보존·망각·수정 (RFR) | ContraMamba RFR | L10 (P6) |

---

## 8. 제거·대체하는 기존 구조

| 제거 / 대체 | 이유 |
|---|---|
| 표현식 문법을 **주된** 표현 수단으로 쓰는 것 → 이력 특징 은행 + 계수 성장 (문법은 은행의 선택적 특징원) | 사람 연산 목록이 표현 한계를 정함 (GC, R008 E5). 내용 효과 경로가 아님 (P1) |
| GKC 생성 신용을 제안기 가중에만 쓰는 것 → 사전 연결로 측정되는 자식 부호 길이 절감 | P1: 제안 전용 지식은 예산 절단에서만 영향 |
| JEPA EMA 목표 인코더, 잠재 전용 손실 → 접지 시험 | P4(c): 목표 의미 비식별 |
| 선형 Koopman 폐쇄를 원 관측 lift에 강제 → 예측 상태 위의 연산자 + relift 선택 | R004: 닫히지 않는 세계에서 예측을 해침 |
| 인증 항목의 불변 **믿음** → 불변 정체성 + 수정 가능 사후 | P6, V5 |
| 직교 Procrustes 정렬 → 서명 GL 최소제곱 | P3, V3 |
| 국소 커널 신용, shared_resid, branch (R007 폐기 유지) | R007 E2 |
| Delta 쓰기, 덧셈 편향 부모, 혼합 판독 (ASTRA A-1, L0, A-10) | 기존 반증 유지 |
| 입력 특징을 동결하며 늘리는 성장 → 넓은 입력 + 계수 재선정 | N7, RPI |

---

## 9. 예상 실패 조건 (구조 자체의 위험)

1. **선형 예측 상태의 한계.** 은행 특징의 선형 함수로 시험을 예측하지 못하는 세계가 있다. 강한 비선형 + 부분관측 (pend 숨은 매개, mode 곱셈)에서 GRU에 질 수 있다. 완화: 은행 확장, relift, QPA-1 학습 인코더.
2. **시험 폭발.** $|A|^H$. 무작위 단어 표본과 연산자 전개로 줄인다. 길게 겹치는 단어의 분산이 클 수 있다.
3. **적용성 다중성.** 항목이 많아지면 거짓 ACCEPT가 늘어난다 (V2 무관 세계 n=24에서 1.07). e-process 배당이 필요하다 (HQ-2).
4. **외삽.** 사전이 지지 밖에서 맞는다는 보장이 없다. 진자 외삽 열세는 그대로 남을 수 있다.
5. **계수 검정의 과소 검출.** 약한 모드 미검출은 예측에는 무해했다 (V4). 장기 지평에서는 해로울 수 있다.
6. **상징 법칙 형성 부재.** QPA는 새 연산(함수 형태)을 만들지 않는다. 사전·부분공간·도식 수준의 지식만 만든다. 상징 법칙 발견은 후보 D (문서 05)나 법칙 가지가 필요하다.
7. **은행 폭 비용.** 넓은 저장소가 기억 예산을 먹는다. N4 교차점을 기대보다 오른쪽으로 민다.
