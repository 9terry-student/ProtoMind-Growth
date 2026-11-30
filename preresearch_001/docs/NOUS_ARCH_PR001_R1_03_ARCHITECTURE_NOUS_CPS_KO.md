# NOUS-ARCH-PR001-R1-03 — 최종 아키텍처 결정: NOUS-CPS (Compositional Predictive-State)

연구 ID NOUS-JEPA-ARCHITECTURE-PRERESEARCH-001 (개정 1) · 2026-12-01 · 출처 `EXTERNAL_RESEARCH_AGENT` · 설계 (탐색적 근거)

## 1. 결정

**선택: NOUS-QPA를 근본적으로 고친 새 구조, NOUS-CPS (Compositional Predictive-State).**

한 문장: **지식은 예측 상태를 기술하는 어휘(부호)다. 새 지식은 그 어휘로 짧게 기술되는 예측 구조이고, 기술 길이가 줄어들 때만 입장한다.**

| 후보 | 판정 | 이유 |
|---|---|---|
| KC-LOOM 근본 재설계 | 기각 (부분 계승) | 제안 경로는 내용 불변이다 (P1, R008 E2). 선별 예산·공동 잔차 목적·LIVE 입장 같은 형성 절차가 R008 실패의 원인인지는 가설 (H-alt4)이며 X2-0에서 판별한다. 남길 것은 문법의 연산 종류 (곱·기억·지연·게이트)와 행동별 연산자다 |
| NOUS-QPA 그대로 발전 | 기각 (핵심 계승) | QPA의 사전·적용성·서명·충분통계는 맞다. 그러나 지식의 주 경로를 사전으로 둔 것, 고정 넓은 은행, 유한 창 + 고정 감쇠 상태, 탐구의 식별 항이 R008 최종과 V6–V10에서 한계로 드러났다 |
| 개조된 JEPA 중심 | 기각 (부품) | 자기 목표 JEPA는 지속성으로 방향을 고른다 (P4′, V6a 1.75). 접지 + 폐쇄 손실의 신경 인코더 (CPS-1)로만 쓴다 |
| 새 Koopman / 상태 공간 구조 | 흡수 | 행동 게이트 IIR 필터 상태와 행동별 연산자가 CPS의 상태층이다. Koopman 불변성은 P9의 성립 조건으로 남는다 |
| 완전히 새로운 구조 | 보류 | 어휘 밖 원리 (H-alt3)는 CPS-3 (어휘 압축)과 라이브러리 학습으로 이후 단계에서 다룬다 |
| 복수 후보 경쟁 | **제한적으로 채택** | 주 구조는 CPS 하나다. 강한 경쟁자 세 가지를 같은 실험에서 대조한다: K2_meta (분포 내 상각 추론), 신경 재귀 직접 학습 (GRU, 기울기 경로라 승인 시. 승인 전에는 ESN), R008 최선 구성. 별도 아키텍처 개발은 하지 않는다 |

---

## 2. 다른 구조와의 근본적 차이

| 축 | KC-LOOM (R005–R008) | NOUS-QPA (1차) | **NOUS-CPS** |
|---|---|---|---|
| 지식의 인과 경로 | 제안 (후보 생성 순서) | 사전 (평균·적용성) | **어휘 (부호)** + 사전 + 자료 획득 |
| 구조 탐색 | pool 생성 → 잔차 선별 (예산 절단) | 고정 넓은 은행 + 계수 검정 | 어휘의 한 단계 폐포를 **전수 증거 채점**. 색인 비용 $\log\lvert\text{후보}\rvert$ |
| 연속 매개 (극 등) | 고정 메뉴 | 고정 메뉴 | **증거로 연속 정밀화** |
| 시간 상태 | 나무 연산 (lag/win/sum) | 유한 창 + 고정 감쇠 | **행동 게이트 IIR 필터 문법** 위의 형성 |
| 새 지식 판정 | 원장 신용 + 계보 세대 | 베이즈 인자 원장 | 부호 길이 감소 $\Delta L>0$ + 서명 새로움 분류 (MODIFY / COMPOSE / 상태 / 어휘 밖) |
| 생성 신용 | GKC (계보 할인 합) | 자식 부호 길이 절감 (구상) | **부호 길이 신용**: 항목 제거 시 후손 부호 길이 증가 |
| 탐구 | KFV + 생성 항 | KFV-TRQ + 적용성 판별 항 | **EPIG (예상 질의 분포)** + 상위 구조 판별 (같은 예측 공간) |
| 문맥 | select (경성) | 적용성 사후 | 연성 사후 + 변화점 위험률 |
| JEPA | 없음 / 잠재 항 | 접지 시험 상태 학습기 | 접지 + 폐쇄 손실의 신경 인코더 (CPS-1, 조건부) |

### 2.1 가장 가까운 기존 방법과의 차이

| 기존 방법 | 공유하는 것 | CPS가 더하거나 다른 것 |
|---|---|---|
| 베이즈·MDL 구조 탐색: 단계적 회귀 (BIC), 합성 커널 탐색 (Automatic Statistician, Duvenaud et al. 2013), 희소 동역학 식별 (SINDy, Brunton et al. 2016) | 증거·벌점으로 구조를 고르는 탐욕 탐색 | 입장한 구조가 다음 탐색의 어휘가 되는 **생애 간 재귀**, 부호 길이 신용, 서명 새로움 분류, 행동 게이트 IIR 문법 |
| 라이브러리 학습 (DreamCoder, Ellis et al. 2021), 베이즈 프로그램 학습 | 지식 = 재사용 가능한 원시. 압축으로 라이브러리를 키움 | CPS-0은 라이브러리 압축 (CPS-3)을 아직 하지 않는다. 대신 예측 상태·행동 연산자·적용성 사전과 결합하고, 연속 극을 정밀화한다 |
| 스펙트럼 PSR/OOM 학습, 부분공간 식별 (N4SID) | 예측 상태, Hankel 계수 | 고정 특징 대신 **형성된 필터 어휘** 위의 PSR, 지식 항목의 서명 정체성 |
| 능동 학습 (BALD, EPIG, V-최적 설계) | 사후 기반 실험 선택 | 예상 미래 질의 (지식 항목의 시험 포함) 가중, 구조 판별 항 (가설) |
| 위계 베이즈·메타 학습 (K2_meta, 상각 추론) | 적용성, 사전 | 명시 항목 단위의 적용성, 충분통계 위 정확 수정 |

- 그대로 빌려 쓰는 부품: 증거 ridge, MDL 색인 비용, golden section, RRR, 변화점 위험률, V-최적 설계.
- CPS의 새로움은 부품이 아니라 결합 원리 (지식 = 어휘, 입장 = 부호 길이 감소, 정체성 = 서명)에 있다.
- 위 문헌은 이번에 원문을 다시 읽지 않았다.

---

## 3. 수학적 정의

### 3.1 원료와 문법

**원료 (원천) $\mathcal V_0$.** 표준화한 관측 채널 $o^{(i)}$, 행동 지시 $\mathbb 1[a=b]$, 드러난 목표 (가림 포함). 모두 시점 $t$까지의 값이다.

**문법 $\mathcal G$** (`HUMAN_SPECIFIED_PRIOR`). 원천 $s,s'$ (어휘의 원소)에 대해 다음 한 단계 연산을 둔다.

$$
\mathrm{lag}_\ell(s)_t=s_{t-\ell},\quad
\mathrm{leak}_p(s)_t=p\,\mathrm{leak}_p(s)_{t-1}+s_t,\quad
\mathrm{prod}(s,s')_t=s_ts'_t,\quad
\mathrm{gate}_b(s)_t=\mathbb 1[a_t=b]\,s_t .
$$

- 두 단계 복합 $\mathrm{prod}(\mathrm{leak}_p(\mathrm{prod}(s,s')),s'')$를 채널 원천에 한해 허용한다 (V10 comp8h: 목표 없는 중간 개념용).
- $\mathrm{leak}_1$은 적분기다. $\mathrm{gate}_b$와 결합하면 행동 조건 적분 (OMEGA integrator, R008 R9-F)이 된다.

**어휘** $\mathcal V=\mathcal V_0\cup K_{\rm expr}$. 지식 항목의 식은 그대로 원천이 된다. 후보 집합은 $\mathcal C(\mathcal V)=\mathcal G(\mathcal V)$ (한 단계 폐포)이다.

### 3.2 예측 상태와 연산자

입장한 식의 집합을 $S=\{e_1,\dots,e_m\}$라 하자.

- **필터 상태:** $\phi_t=(e_1(h_t),\dots,e_m(h_t))$. leak·lag의 재귀로 갱신되는 IIR 좌표다.
- **예측 상태:** 접지 시험 $\psi$에 대한 축소 계수 회귀 (P4′의 A1–A5)로 $z_t=U^\top\phi_t\in\mathbb R^k$를 얻는다. 계수 $k$는 증거로 정한다 (P5).
- **판독:** $\hat\psi_t=Cz_t+d$.
- **행동 연산자:** $z_{t+1}\approx M_az_t+b_a$. 행동별 베이즈 선형 회귀이고, 실행하지 않은 단어의 예측에 쓴다 ($CM_{w}z$).
- **결손** $\delta_a$를 기록해 유효 지평을 정한다 (P9-4).

필터 상태의 생성 공간은 **일반적으로 닫혀 있지 않다** (검토 반영으로 정정).
- $\mathcal P_a\mathrm{leak}_p(s)=p\,\mathrm{leak}_p(s)+\mathbb E[s_{t+1}\mid h,a]$이다. 원천의 조건부 평균이 생성 공간 안에 있어야 닫히는데, 이것은 세계의 성질이다. lag도 한 단계 짧은 lag가 생성 공간에 있어야 닫힌다.
- 정확히 닫히는 것은 행동 지시 원천의 누적·게이트 필터다 (예: 행동 게이트 적분기).
- 그 밖의 경우에는 결손 $\delta_a$를 재서 유효 지평을 정한다 (P9-4). 연산자는 필터 상태 $\phi$ 위에서 맞추거나, relift (예측한 원천으로 식을 다시 계산)를 연산자 전개와 함께 둔다 (R004–R005 계승). H9-11에서 시험한다.

### 3.3 형성 (구조 입장)

목표 $j$ (시험 하나 또는 묶음)의 현재 구조 $S_j$에 대해:

$$
\Delta L(e\mid S_j,\mathcal V)=\big[\log p(D_j\mid S_j\cup\{e\})-\log p(D_j\mid S_j)\big]-\log\lvert\mathcal C(\mathcal V)\rvert ,
$$

- 로그 증거는 증거 ridge (사전 정밀도 $\tau$를 증거로 선택, $\sigma^2$ 프로파일)로 계산한다.
- $\max_e\Delta L>0$이면 입장하고, 식 안의 모든 극을 증거로 연속 정밀화 (golden section)한다.
- 이를 반복한다. 목표당 상한 $m_{\max}$를 둔다.
- **교체·삭제 단계:** 전진 입장이 끝나면, 입장한 각 식을 지우거나 다른 후보로 바꿨을 때 부호 길이가 줄면 받아들인다. 개선이 없을 때까지 반복하고, 마지막에 모든 극을 공동으로 다시 정밀화한다. V7에서 전진 입장만으로는 대리 특징에 갇혔고, 이 단계가 그것을 해소했다 (V7b).

**어휘 이원 색인 (선택).** 저장 항목을 참조하는 후보의 색인 비용은 $\log\lvert K\rvert+\log 2$, 문법 후보는 $\log\lvert\mathcal C\rvert+\log2$로 둘 수 있다. V7 생애 2에서 쓴 방식이다.

**다목표 공유.** 한 목표에서 입장한 식과 그 leak 하위식은 즉시 어휘에 들어간다. 다른 목표에서 그것을 참조하는 비용이 낮아지는 것이 **지식 재사용의 인과 경로**다 (V10).

### 3.4 지식 항목

| 필드 | 내용 |
|---|---|
| `expr` | 식 (원천·연산·극). 좌표 없는 기능 정의 |
| `sig` | 탐침 이력 집합 $P$ 위의 값 $s_k$ (정체성) |
| `nu` | $(\nu_{\rm lin},\nu_{\rm cl})$, 계수 변화 → MODIFY / COMPOSE / 상태 / 어휘 밖 (P8) |
| `gain` | 입장 시 $\Delta L$, 이후 참조된 후손들의 누적 부호 길이 신용 |
| `stats` | 매개의 충분통계 (P6: 정확 망각·수정) |
| `scope` | 맥락·행동 분포 요약 (적용성 사전) |
| `deps` | 부모 항목 (식 안의 참조) → 의존 DAG |
| `ledger` | ACTIVE / DORMANT (참조 없음) / REVOKED |

**부호 길이 신용** (R008 GKC의 대체):

$$
\mathrm{Cr}(k)=\sum_{j}\Big[L\big(S_j\mid\mathcal V\setminus\{k\}\big)-L\big(S_j\mid\mathcal V\big)\Big].
$$

항목 $k$를 어휘에서 뺐을 때 모든 목표 구조의 최적 부호 길이 증가량이다. 다시 형성하는 비용이 있으므로 근사로 계산한다: 후손 식을 $k$ 없이 다시 쓰는 최소 비용, 불가능하면 다시 형성.

### 3.5 사전과 적용성

연산자·판독 매개 $\theta_{c,a}$에 대해:

$$
p(\theta_{c,a})=\sum_{k}\rho_{c,a,k}\,\mathcal N(\theta_{k,a},\tfrac{\sigma^2}{\tau_k}I)+\rho_{c,a,\varnothing}\,\mathcal N(0,\tfrac{\sigma^2}{\tau_0}I).
$$

- 적용성 사후 $\rho$는 행동별 묶음 증거 (V2 Q형)로 계산한다.
- **맥락 변화**는 변화점 위험률 $\lambda_h$를 갖는 연성 사후로 다룬다. Bayesian online changepoint 방식이다 (Adams & MacKay 2007, 원문 재독 없음).
- 경성 전환은 하지 않는다. $\lambda_h$와 $\tau$들은 경험 베이즈로 정한다 ($\eta$).

### 3.6 탐구

다음 계획 $w$ (행동열)를 고른다.

$$
w^\ast=\arg\max_w\ \underbrace{\mathbb E_{q\sim\bar Q}\big[\mathrm{Var}(\hat y_q\mid D)-\mathrm{Var}(\hat y_q\mid D\cup D_w)\big]}_{\text{예측 분산 감소: 매개 불확실성}}+\underbrace{\sum_{(e,e')\in\text{상위 후보 쌍}}\pi_e\pi_{e'}\,\mathbb E_{q\sim\bar Q}\big[(\hat y^{(e)}_q-\hat y^{(e')}_q)^2\big]_{D_w}}_{\text{구조 판별: 같은 예측 공간}}-\mathrm{cost}(w).
$$

- $\bar Q=\sum_s\gamma^sQ_s$: 현재 시험 + 미완 항목의 시험 + 다음 생애의 예상 시험.
- 두 항 모두 **예측 공간**에서 잰다. 그래서 예측을 바꾸지 않는 식별 (모드 이름 맞히기)은 가치가 0이다 (P11).
- 구조 판별 항은 경쟁 식 (같은 $\Delta L$ 근처)의 예측이 갈리는 곳에서 자료를 모은다. **탐구가 형성을 가속하는 기제**라는 가설이다 (R008 E1 KFV 효과의 설명 후보).
- **주의.** 구조 판별 항은 P11에서 유도한 것이 아니다. 단위 가중으로 더하면 P11이 없앤 자유 교환이 다시 생긴다. 모형 사후 아래 "모형 간 예측 분산의 기대 감소"로 유도해야 가중이 정해진다. 현재는 가설이며 H9-5에서 시험한다. V8은 이 항을 시험하지 않았다.
- $\epsilon$ 무작위화와 propensity 기록을 유지한다 (yoked·교차 yoked 대조 가능성).

### 3.7 수정·망각·예산

P6를 그대로 쓴다.

- **하향 갱신:** 충분통계에서 자료를 뺀다.
- **의존 재계산:** DAG 위상 순서로 다시 계산한다.
- **DORMANT 항목:** 서명과 식만 남긴다 (기억 예산, 경로 R4).
- 모든 실측 CPU·저장 실수를 회계한다.

---

## 4. 의사코드 (CPS-0, 기울기 없음)

```text
class CPSCore:
    V      : vocabulary = channels ∪ action-indicators ∪ revealed-targets ∪ K.exprs
    K      : knowledge store {expr, sig, nu, gain, stats, scope, deps, ledger}
    S[j]   : admitted structure per test j
    post   : per (context-posterior, action) sufficient statistics of readout/operator params
    eta    : hyper-parameters (index-cost scale, hazard λ_h, prior strengths τ)

    step(o_t, a_t):
        φ_t   ← update IIR filters of all admitted exprs (O(|S|))
        z_t   ← Uᵀ φ_t ; ψ̂ ← C z_t                        # predictive state
        post  ← rank-one update of sufficient statistics (context posterior with hazard λ_h)
        a_{t+1} ← inquiry(plan over words w, EPIG + structure discrimination, ε-random, log propensity)

    consolidate():                                       # every N episodes
        for j in tests (order shuffled; order sensitivity logged):
            repeat:                                           # forward admission
                e*, ΔL ← argmax_{e ∈ G(V)} ΔL(e | S[j], V)    # exhaustive one-step closure
                if ΔL ≤ 0: break
                S[j] ← S[j] ∪ {refine_poles(e*)}
            repeat:                                           # swap / delete (V7b)
                S[j] ← best of {S[j]\{e}} ∪ {S[j]\{e} ∪ {e'} : e' ∈ G(V)} if code length drops
            until no improvement; refine all poles jointly
            for e in S[j]:                                    # commit to K only after swap
                for s in [e] + leak_subexprs(e):              # vocabulary growth
                    if s ∉ K: K.add(s, sig=s(P), nu=novelty(s, K), skeleton=shape(s), deps=refs(s), gain=ΔL(e))
        rank k ← evidence / circular-shift null (P5);  U, C ← RRR(φ, ψ)
        M_a  ← Bayesian regression of z_{t+1} on z_t per action, prior from K (applicability ρ)
        credit(K) ← code-length credit (ablation of each item, approximate)
        ledger: items with no referencing structure → DORMANT
        eta ← empirical Bayes

    revise(item k, data revoke/add):                     # P6
        downdate stats; recompute descendants in topological order of deps
```

---

## 5. 지식 형성과 후속 학습의 인과 경로

```text
자료 D_c (탐구가 고름)
  → 형성: ΔL(e)>0 인 식 e 입장 (부호 길이 감소)
  → 저장: 항목 k = (expr, sig, ν, deps)
  → 다음 맥락·목표에서 세 경로로 작용
      (a) 어휘: k를 참조하는 식의 색인 비용이 낮아짐 → 작은 n에서 입장, 탐색 후보 감소 (R2·R3; V9b, V10b·c)
      (b) 사전: k의 매개 통계가 연산자 사전 성분 → 적용성 ρ로 가중 (R1; V2)
      (c) 탐구: k를 포함하는 경쟁 구조의 예측 불일치가 다음 실험을 고름 (R5; V8)
  → 새 항목 k' (COMPOSE: ν_lin>0, ν_cl≈0) … 재귀
```

**개입으로 식별 가능한 인과 주장** (R009의 내용 대조):

| 개입 | 예측 |
|---|---|
| 항목 제거 (어휘 ablation) | 후손 형성 지연·실패. 부호 길이 신용 > 0 |
| 내용 교체 (다른 세계에서 형성된 항목) | 대개 이득이 없다. 증거가 색인 비용을 넘으면 일부 입장한다 (V10). 아주 적은 자료에서는 약하게 해롭다 (V7 생애 2: 1.08–1.24) |
| 값 뒤섞기 (주변 분포 유지) | 이득 없음 (V9: KB_SHUF/KB 65–95배) |
| 부모 수정 (P6) | 후손 재계산 → 후손 오차 변화 |

R008 GKC 개입 (생성 경로 차단)과 같은 설계다. CPS에서는 어휘가 인과 경로이므로 신호가 생길 것으로 예측한다 (H9-3).

---

## 6. 능동 탐구와 표현 학습의 상호작용

1. **표현 → 탐구.**
   - 새로 입장한 항목은 새 시험 (그 항목의 예측)과 새 경쟁 구조를 만든다. 탐구의 목표 분포 $\bar Q$와 판별 대상이 바뀐다.
   - 상태 계수가 늘면 연산자 식별에 필요한 들뜸 방향이 늘어난다 (P9-5).
2. **탐구 → 표현.**
   - 구조 판별 항이 경쟁 식의 예측이 갈리는 영역에 자료를 모아 $\Delta L$의 차이를 키운다. 그 결과 형성이 빨라진다.
   - R008 E1에서 KFV 경험이 기능적 gen2 형성을 3/12에서 10–12/12로 바꾼 현상의 기제 가설이다.
3. **식별–예측 교환의 해소.** 두 항이 모두 예상 질의의 예측 공간에서 측정되므로, 질의와 무관한 식별은 가치가 없다. 미래 질의에 필요한 식별은 $\bar Q$를 통해 자동으로 가치를 얻는다 (V8a).
4. **교차 yoked만이 상호작용을 잰다.** 같은 지식의 학습기에게 자료 선택은 무시 가능하다 (P11). 상호작용 효과는 지식이 다른 학습기의 계획을 바꿔 소비시키는 설계로만 측정된다.

---

## 7. 표현 성장과 기능적 지식 형성

| 성장 | CPS에서의 연산 | 판정 |
|---|---|---|
| 시간 구조 형성 | 필터 문법 (lag/leak/gate) 입장, 교체·삭제, 극 정밀화 | $\Delta L>0$. V7: 단일 필터 가족 20/20. V7b: integrator·mixed 참 구조 정확 형성 |
| 기능 개념 | 어휘 위 한 단계 합성 (prod, leak∘prod, …) | $\nu_{\rm lin}>0,\ \nu_{\rm cl}\approx0$ (COMPOSE) |
| 목표 없는 중간 개념 | 두 단계 복합 후보의 하위식을 항목으로 저장 | V10 comp8h: gen1이 y1 구조의 하위식으로 형성 |
| 상태 개념 | 예측 상태 계수 증가 | 원형 이동 영분포 + 증거 (V4) |
| 연산자 개념 | 자주 쓰는 단어의 합성 연산자를 캐시 | 계산 절약 (R3). 내용 효과로 해석하지 않음 |
| (CPS-3) 원시 연산 | 저장소 압축으로 새 문법 원소 | 미시험 [추측] |

**큰 은행과의 구분 (지시서 요구).**
- 큰 은행은 매개만 학습한다. 형성은 **저장 가능한 구조**를 고른다.
- 같은 자료에서 형성이 은행보다 정확하다: V7 단일 필터 가족 0.13–0.89, V7b 교체·삭제 이후 0.14–0.86, V9 같은 어휘의 선택 없는 은행 대비 생애 3 오차 0.012–0.31배. 전진 입장만 쓰면 다중 필터 구조에서 은행보다 나빠질 수 있다 (V7 mixed 2.0).
- 형성이 만든 구조만이 다음 지식의 어휘가 된다.

---

## 8. 실제 코드 계승 범위

| 출처 | 가져오는 것 | 방식 |
|---|---|---|
| 이 선행 연구 `preresearch_001/code` | `common.evidence_ridge`, `tci`, `label`; V5 `Row` (충분통계·하향 갱신); V7 필터 문법·`refine`; V9 `Select`·`novelty`; V10 식 평가기·`key`·`match`·두 단계 후보; V8 EPIG | 복사 후 `cps/` 패키지로 정리 (이 브랜치) |
| R008 `code/kcg/worlds8.py`, R007 `kcd/worlds7.py` (ChainWorld) | 세계 (EVALUATOR) | **읽기 전용 import**, 수정 없음 |
| OMEGA v4.2 `world.py`, `state.py` | 시간 가족 세계, Compact·RPI·history_gru 기준선 | 읽기 전용 import (R008 E5와 같은 경로) |
| ASTRA R41 `unified.LC` (sha256 `248f1bff…e0da`) | K2_init·K2_meta 경쟁자, W2 법칙 | 읽기 전용 import (R008 E4b와 같은 경로) |
| R008 `scripts_r008` | 통계 라벨 규칙, 실행 메타·등록부 형식, 평가자 격리 정적 스캔, seed 충돌 판정 | 형식·규칙 재사용, 코드 복사 시 출처 기록 |
| R008 Core (kfv_r7, kfvgen_g, TT_temporal_knowledge, select) | **대조 팔로만** 실행 | 수정 없음 |

**계승하지 않는 것 (CPS 코어 안):**
- KC-LOOM 식 나무 생성기·pool·선별·GKC·SHADOW·schema 기계
- 고정 넓은 은행
- 유한 창 상태
- EMA 목표 JEPA
- 경성 문맥 전환
- 식별 항 탐구

---

## 9. 복잡도

| 연산 | 비용 |
|---|---|
| 단계 갱신 | $O(\lvert S\rvert+k^2)$ |
| 한 라운드 형성 | 후보 수 $\lvert\mathcal C\rvert=O(\lvert\mathcal V\rvert^2g+\lvert\mathcal V_0\rvert^3g)$ ($g$ = 극 격자) × 증거 1회 $O(nd^2)$ |

- V10 (8 채널, $\lvert\mathcal C\rvert\approx$ 800–1,900, $n=3{,}136$)은 한 루트 전체 (4 목표 × 5 팔)에 약 25 CPU-s가 들었다.
- R009에서는 열 추가의 Schur 보수 갱신 (후보마다 $O(nd)$)과 행동 묶음 충분통계로 줄인다.
- **어휘가 커지면 색인 비용 $\log\lvert\mathcal C\rvert$가 커진다.** 형성은 자동으로 보수적이 되지만 계산은 제곱으로 는다. DORMANT 강등과 CPS-3 압축이 이를 억제하는 장치다. 한계는 R009에서 잰다.

---

## 10. 예상 실패 조건 (구조 자체의 위험)

| 위험 | 징후 | 대응 |
|---|---|---|
| 문법 폐포 밖의 구조 | 모든 팔이 오라클에 못 미침, $\nu_{\rm cl}>0$ 잔차 | CPS-1 신경 특징, CPS-3 |
| 어휘 폭발 | 후보 수 제곱 증가, 색인 비용으로 형성 정체 | DORMANT, 압축, 증분 증거 |
| 오차 전파 (깊은 재귀) | 깊이별 형성률 급락 | P6 의존 수정, 깊이별 보고 (H-alt5) |
| 탐욕 경로 의존 | 목표 순서에 따라 다른 구조 | 순서 무작위화, 순서 민감도 보고 |
| 곱 구조의 연산자 결손 | 다단계 예측 오차 폭증 | relift 전개 병행, 유효 지평 보고 |
| 자기 생성 자료의 편향 | 탐구 자료에서만 형성, 수동에서 실패 | 수동·yoked·교차 yoked 대조 (R008 E1 설계 계승) |
| 경쟁자 우위 | K2_meta가 분포 내에서, GRU가 큰 $n$에서 우위 | 정직하게 보고. CPS 주장 범위를 그에 맞춰 줄인다 |
| 재구현 의존 | V10 결과가 R008 실제 세계 코드에서 재현되지 않음 | R009 X2-0가 첫 관문 (R1-05) |
| 식별 격차가 작은 세계 | 어휘 유무의 차이가 없다 (V10c: 4 에피소드로 구조 식별) | 식별 격차 조건을 실험에 명시 (R1-05 X2-1) |
