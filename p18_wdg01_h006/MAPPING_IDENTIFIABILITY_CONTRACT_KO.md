# H006 매핑 및 관측 식별 가능성 계약

## 1. 외부 연구자가 지정한 선험 수학 구조 (`HUMAN_SPECIFIED_PRIOR`)

H006의 Core는 열린 대응을 추정하기 위해 다음 수학적 구조를 사전 제공받는다. **이 최적화 절차를 구현했다는 사실은 Core가 리 군(Lie group)이나 선형대수를 발명했다는 증거가 아니며**, 오직 주어진 연산 장치 위에서 Core가 경험으로부터 특정 세계의 대응 파라미터를 추정하고 지식을 재사용할 수 있는지를 검증한다.

1. **연속 직교 매핑 최적화 ($M \in O(3)$):**
   - $O(3) = SO(3) \cup O^-(3)$의 두 연결 성분을 덮는 초기 기준 행렬 $M_0$ (Core 내부 RNG로 생성한 무작위 Haar 직교행렬 256개, H005의 부호 순열 목록을 주입하지 않음)에서 출발.
   - 로드리게스 지수 사상 $M(\omega) = M_0 \exp([\omega]_\times)$ ($\omega \in \mathbb{R}^3$)로 직교 제약을 정확히 보존하며, RFF(Random Fourier Features) 출처 예측기 $f_{\text{src}}(x M, p)$의 해석적 그래디언트 $\nabla_\omega \mathcal{L}$을 이용해 공간적으로 분리된 상위 8개 분지(basin)에서 `L-BFGS-B` 연속 최적화를 수행한다.
2. **비전단 행동 대응 ($\alpha \in \{0,1,2\}^3$):**
   - 주어진 센서 행렬 $M$에 대해 예측 오차가 로컬 행동 $a \in \{0,1,2\}$별로 가법 분해됨을 이용, 각 로컬 행동 $a$가 물리 행동 $p \in \{0,1,2\}$를 독립 선택한다:
     $$\alpha^*(a \mid M) = \arg\min_{p \in \{0,1,2\}} \sum_{i: a_i = a} \| f_{\text{src}}(x_i M, p) - y_i \|_2^2$$
   - 이는 6개 순열($S_3$)뿐 아니라 21개 비전단 행동 별칭($\{0,1,2\}^3 \setminus S_3$)을 자동으로 표현하며, 각 행동별 볼츠만 사후 엔트로피 $H(q_a)$로 행동 비식별성을 측정한다.
3. **검증 기반 일반 선형 매핑 확장 ($M \in \mathbb{R}^{3\times 3}$):**
   - 부분 관측으로 센서가 축소된 경우(`W1c_rec`) 직교 행렬만으로는 숨은 좌표를 복원할 수 없다.
   - 최적 직교해 $M_{\text{orth}}^*$에서 출발해 프로베니우스 정규화 $\lambda \|M\|_F^2$($\lambda=0.025$)를 둔 일반 선형 행렬 $M \in \mathbb{R}^{3\times 3}$을 추가 최적화하되, **적합에 사용하지 않은 별도 검증 분할($\mathcal{D}_{\text{verify}}$)에서 오차가 유의한 여유(`linear_upgrade_margin = 0.018`) 이상 낮아질 때만** 선형 매핑으로 승격한다.

## 2. 적합/검증 분할과 선택 편향 감사

연속 공간 $O(3)$이나 $\mathbb{R}^{3\times 3}$에서 다중 초기값 최적화를 수행한 뒤 같은 데이터로 적합도를 평가하면 음성 대조(`W2`)에서도 낙관적 과적합(selection bias)이 발생한다.

- Core는 C 관측열 $\mathcal{D}_C$($N \ge 6$)를 결정론적 인덱스 분할로 **매핑 적합 집합($\mathcal{D}_{\text{fit}}$, 2/3)**과 **매핑 검증 집합($\mathcal{D}_{\text{verify}}$, 1/3)**으로 엄격히 분리한다.
- 후보 최적화·모델 선택($O(3)$ vs $\mathbb{R}^{3\times 3}$) 및 라우팅 승인 판정(`verify_mse <= scope_verify_mse`)은 **오직 $\mathcal{D}_{\text{verify}}$와 사전 commit된 순차(prequential) 잔차**로만 수행한다.
- 모든 세계에서 $\text{MSE}_{\text{fit}}$, $\text{MSE}_{\text{verify}}$, 및 **선택 편향 격차** $\Delta_{\text{bias}} = \text{MSE}_{\text{verify}} - \text{MSE}_{\text{fit}}$를 함께 기록·감사한다.

## 3. 관측 식별 가능성 계약 (Identifiability Regimes)

| 조건 | 수학적 식별 가능성 | Core의 기대 행동 (H6-D) |
|---|---|---|
| `W1a`, `W1b` | $Q \in O(3)$ 완전 식별 가능 (비선형 RFF 기저가 축 회전 대칭을 깸) | 낮은 $\text{MSE}_{\text{verify}}$, 높은 신뢰도, 채널 라우팅 승인 |
| `W1c_rec` | $x_{C,2}=0$이므로 $M$의 3열은 영공간(비식별)이나, 유효 2열이 3D 잠재상태 $z$를 **기능적으로 완전 복원** | 기능적 동치 매핑 학습, 선형 승격, 낮은 $\text{MSE}_{\text{verify}}$ |
| `W1c_unrec` | $x_{C,2}=0$이고 숨은 $s_2$가 독립 → **베이즈 오차 하한 $> 0$**, 영공간 비식별 | 높은 $\text{MSE}_{\text{verify}}$ 또는 불확실성 보고; 과신 확정 승인 금지 |
| `W1d_act` | 비전단 전역 별칭 $\alpha = [p_0, p_0, p_1]$: 관측상 두 로컬 행동이 동일 물리 행동으로 **정확히 식별 가능** | 비전단 $\alpha$ 학습, 높은 정확도 |
| `W1d_cond` | 조건부 별칭($z_0 \le 0.25$에서 $a_1 \equiv a_0$, $z_0 > 0.25$에서 분기): 단일 전역 $\alpha$로는 불완전 식별 | 행동별 잔차 불일치·엔트로피 증가 감지, 행동 기인 실패로 분리 진단 |
| `W2` | 대응하는 공유 법칙 부재 ($\nexists (M,\alpha)$) | $\text{MSE}_{\text{verify}} > \text{scope\_verify\_mse}$로 라우팅 거절/보류 |

## 4. 센서 오류 vs 행동 오류 분리 진단

1. **Core 내부(비오라클) 진단:** 최적 매핑에서 로컬 행동별 검증 MSE와 1·2위 물리 행동 마진·엔트로피를 기록해, 특정 행동만 틀리는지(행동 기인) 전체 행동이 일괄 틀리는지(센서/법칙 기인)를 구분한다.
2. **평가자 전용(오라클) $2\times 2$ 분해:** `LEARNED_BOTH`, `ORACLE_SENSOR_ONLY`(정답 센서 + 학습 행동), `ORACLE_ACTION_ONLY`(학습 센서 + 정답 행동), `ORACLE_BOTH`(`ORACLE_MAP_FULL`)의 C18/C24 MSE를 동시 보고하여 실패 원인을 센서·행동·결합·표현 한계로 정확히 귀속한다.
