# NOUS-JEPA R008-01 — KC-LOOM-G 모형과 수학

연구 ID NOUS-JEPA-FOUNDATION-008 · 2026-11-30 · 출처 분류 `EXTERNAL_RESEARCH_AGENT`. 독립 DEV 연구 (확증 아님).

## 1. 상속한 것 (R004–R007)

다음은 바꾸지 않고 그대로 쓴다. P0 연속성 검사에서 `GCore(gen="knowledge")`가 R007 `TKnowledgeCore`와 원장·lift 모두 동일함을 확인했다.

- 지식 코어 (R005–R007)
  - 관측 좌표 위의 닫힌형 연산자: 행동별 ridge / NIG.
  - FWL 1단계 잔차 선별.
  - 전향 원장: SHADOW / DEFER / LIVE / CERTIFIED / RETIRED. n_min 3, n_max 16, δ 0.01, H = 10.
  - R007 용량 규칙과 새로움 규칙.
- 표현식 나무 좌표 (R007): `x`, `prod`, `mem(극)`, `gate`. 세대 = 1 + 부모의 최대 세대.
- KFV 탐구 (R007): 사용 분포에 가중한 연산자 불확실성 감소.
- 역할 추상 도식 (R007): 관측 잎 → 역할 변수, 단사 결속.
- 이산 문맥 라이브러리 (R006)와 매개 연산자 문맥 embed (R007).

## 2. 생성적 지식 신용 (GKC, `kcg/gcore.py`)

지식 k의 가치를 두 가지로 나눈다.

**현재 기능 신용.** 원장의 leave-one-out 전향 신용이다.

$$C_{pred}(k) = \overline{\log \frac{e_{\text{without }k}}{e_{\text{with }k}}}$$

입장 이후 에피소드에서 잰다.

**생성적 신용 — Core 쪽 추정.** 계보만으로 계산한다.

$$C_g(k) = \sum_{c:\,k\in par(c),\ c\ \text{admitted}} \frac{1}{|par(c)|}\big(\max(C_{pred}(c),0) + \gamma\, C_g(c)\big),\qquad \gamma = 0.5$$

$$GKC(k) = C_g(k) - \kappa\, n_{screen}(k),\qquad \kappa = 0.001$$

- 자식이 기여하는 것은 자신의 기능 신용뿐이다. 손자의 신용은 할인되어 거슬러 올라온다.
- 실패한 자식은 비용으로만 남는다 (선별 1회 = κ).
- 따라서 자식 수나 LIVE 수를 세는 값이 아니다 (지시서 §4).

**제안기에 쓰는 율.** 선별 1회당 생성 신용을 Core 전체 율 r₀로 수축한다.

$$rate(k) = \frac{C_g(k) + n_0\, r_0}{n_{screen}(k) + n_0},\qquad r_0 = \frac{\sum C_g}{\sum n_{screen}},\ n_0 = 10$$

**생성적 신용 — 참값 (EVALUATOR, R8-E3).** 개입으로 잰다.

$$C_{gen}(k) = \log \mathrm{NMSE}_{64}\big(U_{\neg gen(k)}\big) - \log \mathrm{NMSE}_{64}(U)$$

- $U_{\neg gen(k)}$: t₀ = 24에서 Core를 복제한 뒤, k를 새 가설의 구성 요소로 쓰는 경로만 막은 생애다 (`mask`).
- k는 계속 예측에 쓰이고 원장에서도 판정된다.
- 이후 경험은 같다.
- 이 값은 Core로 돌아가지 않는다.

## 3. 기능적 생성기 (`kcg/gcore.py`)

라운드마다 모든 생성기가 같은 조건을 쓴다.

- 후보 pool은 최대 240개다.
- Core 자신의 1단계 잔차와의 상관으로 값싸게 점수를 매긴다 (행동별 최대 |corr|).
- 상위 30개만 같은 FWL 선별과 원장에 들어간다.

| 생성기 | pool | 비고 |
|---|---|---|
| enum_resid | leaf로 지은 나무, 열거 순서 | R007 |
| random_resid | 무작위 leaf 나무 (깊이 ≤ max) | |
| beam | 지난 라운드의 선별 상위 후보 (입장 안 함)의 자식 | **지식 없는 직접 탐색** |
| knowledge | R007 규칙 그대로 | 잔차 순위 없음 |
| kfunc | 입장 나무를 부모로 한 COMPOSE + MODIFY | MODIFY: 극 변경, 잎 하나 치환, gate 슬롯 변경 |
| kfunc_cpred | kfunc + 부모의 $C_{pred}$ 가중 | 대조 |
| kfunc_gkc | kfunc + 부모의 GKC 율 가중: score = \|corr\| + β·rate/max, β = 0.3 | **KC-LOOM-G** |
| kfunc_shadow | kfunc, 부모에 SHADOW/DEFER 항목 포함 | 중간 지식 |

부모 대조 (kfunc_gkc 위에서, 부모별로 고정):

- **none**: 부모 없음.
- **wrongbind**: 같은 모양, 잎만 재배치.
- **unrelated**: 같은 깊이, 다른 골격, 겹치지 않는 잎.
- **random_deep**: 같은 깊이의 무작위 나무.

## 4. 시간 나무 (`kcg/ttrees.py`, R8-E5)

- R007 연산에 일반적 시간 범함수를 더했다.
  - `sum` (적분, 극 1)
  - `first` (시작 시점 값)
  - `lag k` (k = 1, 2, 4, 8)
  - `win L` (L = 8, 32)
  - `rmax` (부호 있는 최대 크기)
  - OMEGA 넓은 극 (0.45 … 0.993)
- 모든 시간 나무는 다시 부모가 될 수 있다. 예: `sum(prod(x4, first(x0)))`.
- 연산 목록은 HUMAN_SPECIFIED_PRIOR다. 어느 채널에 어떤 조합을 쓸지는 Core가 선별한다.
- 판독은 마지막 행 값이다. 행 전체에 걸친 집계는 연산 자체가 담당한다.

## 5. 탐구 (`kcg/inquiry.py`)

| 정책 | 정의 |
|---|---|
| kfv_belief | 사용 분포의 기준 rollout을 Core 자신의 잠재 모드 모형 (R006 SwitchingLinear)이 현재 모드 신념에서 뽑은 모드로 생성 |
| kfv_mix | 홀수 에피소드는 균등, 짝수는 KFV (고정 혼합, 참조) |
| kfv_adapt | 에피소드마다 균등과 KFV 중 하나를 Core가 고른다 (두 팔 밴딧) |
| kfv_gen | KFV + 열린 가설 자극값 (KC-LOOM-G 생성적 탐구) |

**kfv_adapt의 보상.** Core 쪽에서, 반사실 없이 잰다. 새 에피소드가 아닌, 이전 균등 에피소드로 만든 탐침 집합의 오차 변화다.

$$r_e = \log err_{probe}(\text{before } e) - \log err_{probe}(\text{after } e)$$

- 선택은 사후 평균 보상의 softmax에 10% 균등을 섞는다. 처음 두 에피소드는 균등이다.
- 그래서 Core가 "지금은 수동 경험이 더 유용하다"고 판단할 수 있다.

**kfv_gen.** 열린 가설 h (SHADOW/DEFER와 지난 라운드의 선별 상위)마다 다음을 한다.

1. 실제 에피소드로 teacher-forcing한 나무 상태를 계획의 예측 궤적 위로 진행한다.
2. 자극량 $\sum_t ((v_{h,t}-m_h)/s_h)^2$를 잰다. 이것이 h의 계수에 대해 모일 증거의 양이다.
3. h의 가중 = 1 + 부모 GKC 율 (정규화).
4. KFV와 생성 항을 계획 메뉴 안에서 z 점수로 만들어 더한다.

## 6. 문맥 구조 선택 (R8-E7)

- 이산 라이브러리, embed, forget을 같은 경험과 지식 코어 위에서 함께 돌린다.
- **select**: 할인 (0.8) 누적 전향 손실이 가장 낮은 구조로 예측한다. Core 쪽에서 판단하며, 에피소드를 배우기 전에 채점한다.
- **mix**: exp(−할인 누적 로그 손실) 가중 평균이다.

## 7. 생애 간 지식 (R8-E6)

- **schema**: R007 추상 도식.
- **schema_mod**: 도식의 인스턴스마다 MODIFY 변형 (극·잎·gate)을 함께 제안한다. 부분적으로 바뀐 지식을 다시 맞추기 위해서다.
- **schema_gkc**:
  - 이전 생애의 생성 율 순서로 도식을 방문한다.
  - 재입장한 인스턴스는 그 율을 GKC 사전 (rate_prior)으로 물려받는다.
  - 생성 전략을 생애 간에 옮기는 셈이다.

## 8. ASTRA K2 (공식 LC, 읽기 전용, R8-E4b)

- `unified.LC`는 2-상태 숨은 Markov 모형이다.
  - 전이 확률은 (o, a)의 작은 MLP다.
  - 방출은 모드별 오프셋/기울기를 가진 link(상태·행동 특징)이다.
  - 지원 에피소드에서 Gauss-Newton과 스무딩 책임도로 적합한다.
  - kind (null / transition / base / operator / joint)는 Laplace 증거로 고른다.
- operator / joint kind는 앞 창의 수출 연산자 (17계수 기저)를 특징으로 쓴다. 이것이 EBOF, 즉 기존 지식이 다음 학습 기저가 되는 방식이다.
- R008의 사용 방식:
  - 공식 소스를 그대로 import한다.
  - 초기 메타 파라미터 (K2_init)와, 새 DEV W2 법칙에서 공식 optimizer로 ≤ 300 단계 메타 학습한 파라미터 (K2_meta)를 비교한다.
  - 독립 EM 2-모드 회귀 (EM2)와 비교한다.
  - k2_inquiry: K2의 모드별 예측 차이가 큰 행동을 고른다.

## 9. 통계

- 단위: 독립 root 또는 생애선.
- 비: 단위별 로그 오차비의 평균, t 95% 구간, 승수.
- 라벨 (위에서부터 적용):
  - SUPPORT: 비 ≤ 0.8이고 hi < 1.
  - SUPERIOR_SMALL: hi < 1.
  - NONINFERIOR: hi < 1.10.
  - INFERIOR: lo > 1.
  - UNRESOLVED: 그 밖.
- 전향 지표는 Core 쪽이다. NMSE, 생성 구조, 반사실 위험은 EVALUATOR_ONLY다.
- 모든 생애를 보고한다.
