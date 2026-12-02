# 기존 JEPA 및 자기지도 표현 학습의 표현 붕괴 방지 원리 독립 검토

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **목적**: 외부 코드 검토에서 발견된 `core/neural_co_jepa_g5.py`의 표현 붕괴 반례에 대해 임의의 패치를 덧붙이기 전에, 기존 JEPA 계열 및 자기지도 세계모델 연구가 표현 붕괴를 어떻게 정의하고 해결했는지 원문 논문과 수학적 근거에 기반해 독립적으로 평가하고 CO-JEPA 적합성을 판정한다.
- **범위 기준**: 비경사 분석 (`executed_gradient_steps = 0`, Phase 1A 동결 자산 `cc4c8e0` 불변).

---

## 1. 표현 붕괴의 4계층 분류 (표준 SSL vs 행동 조건부 세계모델)

기존 문헌과 본 연구(P1ST-001 정리 T1)를 종합하면, JEPA 계열의 퇴화 해는 단일 현상이 아니라 4개 계층으로 분리된다.

1. **완전 붕괴 (Complete / Constant Collapse)**: 모든 입력에 대해 $E_\theta(x) \equiv c$ (분산 $0$).
2. **차원·첨도 붕괴 (Dimensional / Spike Collapse)**: 공분산이 저랭크로 붕괴하거나(Jing et al., 2021), 단일 이상치 스파이크($N-1$개 점은 $0$, 1개 점만 $\sqrt{N}$)로 단위 분산 조건만 형식적으로 만족한다.
3. **동역학 무관 방해변수 포획 (Predictable Nuisance / Unstable-Mode Collapse)**: 전역 표현 분포는 비퇴화(심지어 정확한 등방 가우시안 $\mathcal{N}(0, I)$)이나, 행동과 무관한 예측 가능 방해변수(정적 오프셋 $\nu_2$, 평면 진동자 $(\nu_0,\nu_1)$)나 안정 모드만 포획하고 제어·행동 관련 도구 상태를 버린다(본 연구 T1b; Toso, LeCun et al., 2026 `arXiv:2610.07540` Lemma 2; Zeng et al., 2026 `arXiv:2608.05720` Physical Invariance & Counterfactual Dynamics Collapse).
4. **무기억 행동 메아리 함정 (Memoryless Action Echo Trap) 및 비정규 게이지 왜곡 (Gauge Warp)**: 현재 상태의 지속성 없이 직전 행동의 즉각 흔적 $e_{t+1} = h(a_t)$만 부호화하거나(본 연구 T1c), 유한 표본·잡음 하에서 단조 볼록/지수 사상 $\psi(u) \approx e^{\kappa u}$으로 정규 아핀 좌표를 왜곡한다(본 연구 T1a 및 Phase 1A H10 기전 진단).

---

## 2. 기존 JEPA 계열 붕괴 방지 원리 비교 평가

| 방법 / 대표 문헌 | 핵심 붕괴 방지 원리 | 수학적 해 배제 vs 최적화 회피 | CO-JEPA(SOW-1..4) 적합성 및 반례 |
|---|---|---|---|
| **EMA 타깃 + Stop-Gradient** (BYOL Grill et al., 2020; SimSiam Chen & He, 2021; DirectPred Tian et al., 2021 `arXiv:2102.06810`; I-JEPA Assran et al., 2023 `arXiv:2301.08243`; V-JEPA Bardes et al., 2024 `arXiv:2404.08471`) | 타깃 인코더에 경사를 차단하고 온라인 가중치의 지수이동평균(EMA)과 비대칭 예측기의 시간척도 분리로 동시 적응을 방해 | **최적화 동역학 회피(전역 붕괴해 미배제)**. 상수 해 $E \equiv c$는 여전히 손실 $0$인 고정점이다. Tian et al.(2021)은 선형망에서 predictor+stop-gradient의 고유공간 정렬을 보였으나, Mo & Tong(NeurIPS 2024)은 EMA 단독 JEPA 계열에서 분산 표류·붕괴 취약성을 보고했다. | **불충분 (이중 실패)**: (1) 상수 해가 목적함수 전역 최솟값으로 남는다. (2) **T1b 반례**: 정적 방해변수 $z_t = \nu_{2,t}$는 온라인=타깃 고정점($E_{\text{ema}}=E_{\text{online}}$)에서 예측 오차 $0$을 달성해 EMA로 전혀 배제되지 않는다. |
| **VICReg / Barlow Twins** (Zbontar et al., 2021 `arXiv:2103.03230`; Bardes et al., 2022 `arXiv:2105.04906`; `arXiv:2610.32630`) | 각 차원 표준편차 힌지 $\max(0, \gamma - \sqrt{\operatorname{Var}(z)+\varepsilon})$ + 공분산 비대각 억제 | **완전 붕괴 수학적 배제(단, 제한적)**. 상수 해는 $\gamma$ 벌점을 받는다. 그러나 (a) 다차원에서 full-rank를 일반 보장하지 못하며(Chapman et al., 2024), (b) 단일 이상치 스파이크는 $\operatorname{Var}(z)=1$을 만족한다. | **불충분 (T1b + 1D 공백)**: 1차원 스칼라 도구($r=1$)에서 공분산 비대각 항은 공허하며, 정적 가우시안 방해변수 $z_t = \nu_{2,t} \sim \mathcal{N}(0,1)$가 분산 힌지 $0$과 예측 오차 $0$을 동시에 달성한다. |
| **LeJEPA / SIGReg** (Balestriero & LeCun, 2025 `arXiv:2511.08544`; LeWorldModel Maes et al., 2026 `arXiv:2603.19312`) | 임의 1D 투영에 Epps–Pulley 특성함수 검정을 적용해 잠재 분포 전체를 등방 가우시안 $\mathcal{N}(0, I)$로 정합 (Cramér–Wold 정리) | **완전 붕괴·스파이크·무거운 꼬리 수학적 배제**(EMA·stop-gradient 불필요). 단, 유한 표본 특성함수 검정의 기각 한계와 비등방성 비판(`arXiv:2611.31216`)이 제기됐다. | **불충분 + 구조적 충돌**: (1) **T1b 치명 반례**: SOW-1..3의 정적 방해변수 $\nu_{2,t} \sim \mathcal{N}(0,1)$은 이미 **정확한 표준 가우시안**이므로 $\mathcal{L}_{\text{pred}}(\nu_2) + \lambda\mathcal{L}_{\text{SIGReg}}(\nu_2) = 0$ (Toso et al., 2026 Lemma 2와 일치). (2) **게이지 충돌**: 참 정규 좌표 $u_t$가 비가우시안(초기 균등분포 + 양의 평균 이동 $\mathbb{E}[\delta_a]>0$에 의한 비대칭)일 때, 강한 SIGReg는 $z$를 가우시안 코퓰라 $\Phi^{-1}(F_u(u))$로 비선형 왜곡해 $Aff^+(1)$ 선형성을 깨뜨린다(`arXiv:2608.17542`의 저차원 분포 병목 지적과 부합). |
| **역동역학 기반 JEPA** (SMWM Ivashkov et al., 2026; AC-MTM Boylan & Hokamp, 2026 `arXiv:2608.17542`; EP-IDM Toso, LeCun et al., 2026 `arXiv:2610.07540`) | 1-step 잠재 전이 $(z_t, z_{t+1})$ 또는 다중 스텝 양 끝점 $(z_t, z_{t+H})$에서 행동(열) $a_{t:t+H-1}$을 복원(MSE 또는 Action-NCE); Toso et al.은 주 구성(§5.1, Table 9의 `1SP+EP-IDM`)에서 SIGReg **대신(in lieu of)** EP-IDM을 단독 사용하며, `MSP+EP-IDM+SIG`는 선택적 결합 변형 | **완전 붕괴 + 방해변수 포획 수학적 배제**. Toso et al.(2026) Theorem 1은 선형계·정확 복원·충분한 행동 여기 하에서 도달 가능 불안정 부분공간의 단사 보존을 증명. Boylan & Hokamp(2026)는 상수 인코더가 우연 수준(chance bound)을 못 넘김을 증명. | **1-step 단독은 T1c 반례 / 다중 스텝 EP-IDM 단독은 척도 축소·다대일 비가역성·게이지 미강제**: (1) **1-step 역동역학 단독**: 무기억 메아리 $e_{t+1} = h(a_t)$가 1-step 역동역학 손실 $0$ 달성(T1c). (2) **다중 스텝 EP-IDM 단독(SIGReg 없음, $H \ge 2$)**: 정적 방해변수와 무기억 메아리는 배제하나, **(a) 척도 축소-디코더 팽창 퇴화**: 비제약 신경 분류기 $g_\phi(z_0, z_H)$와 MSE 예측 오차 $E_{\text{act}}(z, T)$를 결합하면 $z \mapsto \epsilon z$, $g_\phi$ 입력 가중치 $\mapsto \epsilon^{-1}$ 변환이 EP-IDM 손실을 불변으로 유지한 채 $E_{\text{act}} \propto \epsilon^2 \to 0$으로 무력화한다; **(b) 가환·역원 단어 다대일 비식별성**: SOW-1..3에서는 `shift_p∘shift_m = id`, `scale_up∘scale_dn = id` 등 서로 다른 행동열이 동일 끝점 $(z_0, z_H)$로 매핑되므로 끝점 역동역학이 원천적으로 불량 조건(ill-posed)이며 보조 분류 헤드의 경사가 $Aff^+(1)$ 선형성과 경쟁한다; **(c) SIGReg 병용 변형(`+SIG`)**은 척도 축소는 막지만 비가우시안 $u_t$의 아핀 게이지와 충돌한다. |
| **PhyLatent / 반사실적 분기 분리** (Zeng et al., 2026 `arXiv:2608.05720`) | 전역 비붕괴와 별개로 물리 불변성·상태 구별성·반사실적 행동 분기 분리 경로 추가 | 경험적 개선을 입증했으나, 학습 중 시뮬레이터의 물리 상태(Physical Grounding) 지도 신호를 사용 | **정보 경계 위반**: CO-JEPA는 평가기 잠재 상태 $s_t, u_t$의 학습 노출을 엄격 금지(P05/P18)하므로 지도 물리 접지 경로를 채택할 수 없다. |

---

## 3. 핵심 질문(사용자 지침 §5)에 대한 독립 판정

1. **수학적 붕괴해 배제 vs 최적화 과정의 붕괴 회피는 어떻게 다른가?**
   - I-JEPA/V-JEPA의 EMA+stop-gradient는 상수 해를 손실의 전역 최솟값으로 남겨 둔 채 최적화 궤적이 거기 빠지지 않기를 기대하는 **동역학적 회피**다. 반면 VICReg·SIGReg·역동역학(Action-NCE/EP-IDM)은 퇴화 해의 목적함수 값 자체를 양의 하계로 들어 올리는 **수학적 해 배제**다. 본 연구의 `neural_co_jepa_g5.py` 반례가 보여 주듯, 목적함수 자체가 퇴화 해를 전역 최솟값($L=0$)으로 허용하면 옵티마이저가 정상적으로 하강할수록 오히려 붕괴로 수렴한다.
2. **기존 해결 방법을 그대로 써도 CO-JEPA에 충분한가?**
   - **아니오.**
     - 분포 정합(VICReg/SIGReg) 단독 $\implies$ 정적 가우시안 방해변수 $z_t = \nu_{2,t} \sim \mathcal{N}(0,1)$가 예측·분포 손실 모두 $0$ (T1b 실패).
     - 1-step 역동역학 단독 $\implies$ 무기억 행동 메아리 $z_t = e_t$가 1-step 역동역학 손실 $0$ (T1c 실패).
     - 다중 스텝 EP-IDM 단독(Toso et al. §5.1 주 구성, SIGReg 없음) $\implies$ T1b·T1c 0-손실 반례는 피하지만, (a) 신경 역동역학 헤드 가중치 팽창으로 인코더 척도를 $\epsilon \to 0$으로 축소해 $E_{\text{act}} \to 0$을 무력화할 수 있고, (b) 가환·역원 행동열(`shift_p∘shift_m = id`)의 다대일 끝점 매핑에서 보조 분류 손실이 $Aff^+(1)$ 아핀 선형성과 무관한 경사를 도입한다. SIGReg를 병용하면(`+SIG`) 비가우시안 $u_t$의 아핀 게이지와 충돌한다.
3. **기존 붕괴 방지 원리와 CO-JEPA 연산 구조 학습 사이에 충돌이 존재하는가?**
   - **예.** SIGReg처럼 전역 가우시안 분포 $\mathcal{N}(0,1)$을 강하게 강제하면, $Aff^+(1)$ 전이 하에서 비가우시안 분포를 갖는 참 정규 좌표 $u_t$를 비선형 가우시안 코퓰라로 왜곡해 아핀 강성(T2a)과 정면 충돌한다.
   - 반면 **VICReg의 표준편차 힌지 원리**(원문 Bardes et al., 2022의 비제곱 $\max(0, \gamma - \sqrt{\operatorname{Var}(z)+\varepsilon})$를 제곱 힌지 $\max(0, 1 - \sqrt{E + \varepsilon})^2$로 확장해 정확한 Rayleigh 등가성을 부여)는 전역 분산 대신 **CO-JEPA의 두 인과-지속 잔차($E_{\text{null}}(z), E_{\text{no-state}}(z)$)**에 적용할 때 아핀 게이지와 충돌하지 않으면서도 완전 붕괴·모든 행동 독립 방해변수·모든 무기억 메아리·선형 혼합물을 동시에 수학적으로 배제한다(`docs/06` 정리 N1).
4. **결론**: 기존 연구의 핵심 통찰(VICReg 표준편차 힌지의 $O(1)$ 복원력, LeJEPA/SIGReg가 경고한 스파이크·무거운 꼬리 퇴화 억제, 역동역학 연구의 제어 관련 신호 필요성)을 계승하되, **CO-JEPA 고유의 이중 여기 힌지(Dual-Excitation Hinge) + 아핀 불변 첨도 상한 힌지**로 통합하는 것이 최소 복잡도의 원칙적 해법이다(단, 고잡음 1차 메아리 정렬 편향 N-C3·유한 표본 암기 경계 N-C2·비볼록 최적화 N-O1 등의 한계는 `docs/06` §5에 정직하게 명시하며 실증 검증한다). 또한 Phase 1B `G-MIXDOG-05`에서는 **SIGReg-JEPA**와 **1-step/다중 스텝 역동역학(IDM)-JEPA**를 동등 예산 경쟁 기준선으로 직접 구현해 문헌 대비 실증 비교를 수행한다.
