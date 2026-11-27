# ProtoMind-OMEGA v2.6-KRC (`H-OMEGA-KRC-001`) — 경쟁 수학적 아키텍처 연구 및 최종 명세

- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 가설 ID: **`H-OMEGA-KRC-001`** (*Knowledge Recursive Composition: Acyclic Functional Parent-Calling Revisions, Anti-Copy Novelty Verification, and Endogenous ELP Inquiry*)
- 운영 원칙: **100% CPU 과학 실험 중심** (GPU Notebook·GPU 인프라 작업 제외)

---

## 1. Phase B2 — 6대 경쟁 수학적 접근 독립 비교 및 선정 근거

| 후보 접근 | 수학적 정의 & 정보 흐름 | 계산 복잡도 | 예상 실패 / 반증 조건 | 선정 / 역할 |
|---|---|---|---|---|
| **H1. 비순환 기능 부모 호출 합성 Revision DAG (`KRC-FuncDAG`, 채택)** | $K_j^{(r)}(\tilde{x}_t) = F_j^{(r)}(\tilde{x}_t, \{c_p(\tilde{x}_t)\Phi_p^{(r_p)}, c_p(\tilde{x}_t)F_p^{(r_p)}\}_{p \in \mathcal{P}_j})$, 깊이 $d_j \in \{0,1,2\}$ 엄격 제한($p \in \mathcal{P}_j \implies d_p < d_j$). 생애 중 잔차 상관으로 부모 자율 선택 + 비복사 신규성 게이트($\nu_{\text{novel}} \ge 0.15$) + Anti-Offloading 백본 보존 손실 | $O(K \cdot d_{\max})$ (고정 깊이 $\le 2$, 순환 0, 폭발 차단) | 부모 호출이 단순 복사거나 `Parents_Blocked_During_Learning` / `Irrelevant_Parents` / `ConstNorm_Sham` 대비 자식 획득 속도를 개선하지 못하면 반증 | **주 선정 아키텍처 (`KRC_Unified`)** |
| **H2. 지식 압축·백본 내재화 (`KRC-Internalize`, 경쟁 구현)** | 인증 Revision 출력을 주기적으로 공유 백본으로 증류($\mathcal{L}_{\text{distill}} = \lambda \|\hat{\mu}_{\text{base}} - \operatorname{detach}(\hat{\mu}_{\text{full}})\|^2$)하여 추론·신규 적응 시 부모 호출 없이 백본 단독 활용 | 추론 시 $O(1)$ 백본만 실행 | 다중 문맥에서 백본 간섭(catastrophic interference)으로 기존 지식 보존 실패 시 반증 | **직접 CPU DEV 경쟁 대조군 (`KRC_Internalize`)** |
| **H3. 지식 조건화 구조적 초기화(Ridge/SVD Init) 전용** | 신규 Revision의 초기 가중치만 부모 특징의 Ridge 회귀로 설정하고 이후 독립 실행 | $O(r^3)$ 1회 | 비선형 상호작용($K_1 \odot K_2$) 표현 불가, 깊어지는 조합 표현력 한계 | 기각 (선형 초기화 한계) |
| **H4. 지식 조건화 메타-학습률/경사 방향 변조 전용** | 부모 출력이 신규 파라미터의 학습률·경사 투영만 조절 | $O(|\theta|)$ | RKG-002에서 약한 효과 확인, 명시적 조합 함수 $K_2(K_1)$ 부재 | 기각 |
| **H5. 공유 표현 내부 계층적 라우팅(MoE-like)** | 공유 은닉층에 소프트 라우터로 전문가 계층 추가 | $O(L \cdot E)$ | v2.4에서 공유 인코더 드리프트(`35.2%`)로 기능적 불변성 붕괴 확인 | 기각 (B6 의미 보존 불가) |
| **H6. 강력한 비모듈형 단일망 + Anchor Replay (`Monolithic`)** | 명시적 모듈 없이 밀집 GRU+MLP + 리플레이 | 최저 오버헤드 | 조합·재귀·장기 보존 환경에서조차 `KRC`를 Pareto 우월로 압도하면 `H-OMEGA-KRC-001` 반증 | **필수 최강 기준군 3종** (`SameWidth`, `ActiveMatched`, `MaxMatched`) |

---

## 2. OMEGA v2.6-KRC 최종 수학적 명세

### 2.1 인코더-불변 궤적 · Anti-Offloading 백본 · 경쟁 설명 분기
1. **인코더-불변 감각운동 궤적** $\tilde{x}_t = [o_t;\, \bar{o}_t^{(0.5)};\, \bar{o}_t^{(0.85)};\, a_t;\, a_{t-1}] \in \mathbb{R}^{18}$ (파라미터 0 → GRU 변화에 대해 드리프트 `0.0`).
2. **공유 백본 + 경쟁 내부 설명 분기 ($H^{(1)}, H^{(2)}$)**:
   $$h_t = \operatorname{GRU}_\theta([o_t; a_{t-1}], h_{t-1}) \in \mathbb{R}^D, \quad z_t = \operatorname{MLP}_{\text{base}}([h_t; o_t; a_t])$$
   $$\hat{\mu}^{(e)}_{t+1} = o_t + \operatorname{Head}^{(e)}(z_t) \;\; (e \in \{1, 2\}), \quad \hat{\mu}^{\text{base}}_{t+1} = \tfrac{1}{2}(\hat{\mu}^{(1)}_{t+1} + \hat{\mu}^{(2)}_{t+1})$$
3. **Anti-Offloading 백본 보존 손실 (Phase A3 해결)**:
   $$\mathcal{L}_{\text{main}} = \mathcal{L}_{\text{NLL}}(\hat{\mu}^{\text{full}}, y) + \underbrace{0.25\,\mathcal{L}_{\text{NLL}}(\hat{\mu}^{\text{base}}, y)}_{\text{Anti-Offloading}} + 0.35\,\mathcal{L}_{\text{comp}}(H^{(1)}, H^{(2)}) + 0.20\,\mathcal{L}_{\text{res}} + 0.50\,\mathcal{L}_{\text{replay}}$$
   (`KRC_Internalize` 경쟁군에서는 추가로 $0.20\,\|\hat{\mu}^{\text{base}} - \operatorname{detach}(\hat{\mu}^{\text{full}})\|^2$ 내재화 증류를 적용한다.)

### 2.2 비순환 기능 부모 호출 Revision DAG ($K_j^{(r)}$, 깊이 $d_j \in \{0, 1, 2\}$)
각 Revision $K_j^{(r)} = (\Phi_j^{(r)}, F_j^{(r)}, C_j^{(r)}, W_j^{(r)}, \mathcal{P}_j^{(r)}, d_j, E_j^{(r)})$는 다음을 만족한다:
1. **자율 부모 선택 (인간 레이블 무사용)**: `SHADOW_HOLD` 후보 $K_j$가 미설명 잔차 $e_t = y_t - \hat{\mu}^{\text{full}}_t$에서 생성될 때, 현재 불변 아카이브의 모든 `CERTIFIED` Revision $p$ (단, $d_p < 2$, 비순환 보장!)에 대해 잔차 정렬 설명력(중심화 Ridge $R^2(c_p[\Phi_p; F_p] \to e_t)$)을 계산하여 $R^2 > 0.03$인 상위 최대 $m=3$개를 **실제 기능 부모 바인딩** $\mathcal{P}_j = [(c_{p_1}, r_{p_1}), \dots]$으로 확정하고 $d_j = 1 + \max_{p \in \mathcal{P}_j} d_p$ (부모 없으면 $d_j = 0$)로 설정한다.
2. **실제 기능적 부모 호출 및 쌍선형 합성**:
   부모 Revision들은 **토폴로지 깊이 순서($d=0 \to 1 \to 2$)**로 불변 평가되어 고정 차원 부모 특징 $\mathbf{p}_j(\tilde{x}_t) \in \mathbb{R}^{3 \cdot 16}$을 구성한다:
   $$q_{\text{par}}(\mathbf{p}_j) = \tanh\!\Big(W_{p,j}\,\mathbf{p}_j + W_{\text{pair},j}\big[(A_j \mathbf{p}_j) \odot (B_j \mathbf{p}_j)\big]\Big) \cdot \mathbb{I}[\|\mathbf{p}_j\|_1 > 0]$$
   $$\Phi_j^{(r)}(\tilde{x}_t, \mathbf{p}_j) = \tanh\!\Big(W_{x2,j}\,\operatorname{SiLU}(W_{x1,j}\tilde{x}_t) + W_{xp,j}\,q_{\text{par}}(\mathbf{p}_j)\Big), \qquad F_j^{(r)} = W_{\text{out},j}\,\Phi_j^{(r)}$$
   - **불변 아카이브 계보 보존 (Phase B6)**: 인증된 Revision은 `SUPERSEDED_DORMANT`로 주 추론에서 비활성화되더라도 **불변 스냅샷 아카이브에 영구 보존**되므로, 기존 자식 $K_j$가 호출하는 부모 Revision $(c_p, r_p)$의 의미는 부모가 새 Revision $(c_p, r_p+1)$로 분기하더라도 **정확히 `0.0` 드리프트**로 유지된다!
3. **비복사 신규성 게이트 (Phase B5)**: 조합 자식($|\mathcal{P}_j| > 0$)이 `PROVISIONAL`로 승격하려면 독립 검증 배치에서:
   - 문맥 국소 반사실 이득 $\bar{g}^{\text{loc}}_j \ge \tau_{\text{prov}}$ (`0.018` nats, `>= 1.9 SE`), **AND**
   - **비복사 신규성 점수(Non-Copy Novelty)**:
     $$\nu_{\text{novel}}(K_j) = 1 - R^2_{\text{lin}}\!\Big(\{c_p F_p\}_{p \in \mathcal{P}_j} \longrightarrow c_j F_j\Big) \ge 0.15$$
     즉, 부모 출력들의 임의 선형 결합으로 복제할 수 없는 **새로운 비선형·관계적 변환**을 학습했을 때만 승격한다!

### 2.3 Phase B4 — 6종 직접 부모 인과 개입 및 Zero-Influence 신규 문제 재사용
1. **자식 지식 창조 인과 개입 (`run_child_creation_causal_test`)**:
   동일한 신규 조합 문제와 동일한 경험 스트림에서 새 자식 Revision $K_j$를 **6개 조건**으로 독립 학습 비교:
   - `Real_Parents` (자율 선택된 실제 불변 부모 호출)
   - `Parents_Blocked_During_Learning` (학습 중 부모 호출 차단)
   - `Irrelevant_Parents` (무관한 메커니즘의 인증 부모로 대체)
   - `ConstNorm_Sham_Parents` (상수-RMS 노름 비선형 정보파괴 Sham, `corr(norm, c_p) == 0.0`, MLP $R^2 \le 0$)
   - `Corrupted_Parents` (부호 반전·오염 부모 주입 → 성능 저하·게이트 거부 검증)
   - `Post_Creation_Parent_Ablation` (`Real_Parents`로 생성 후 추론 시 부모 호출 제거 → 추론 의존도와 학습 촉진 분리!)
2. **신규 프로브 선택 재사용**: v2.5에서 검증된 `ParentOut_OFF` + 비대칭 0-초기화 FiLM/쌍선형 뱅크 + 동일 지속 Adam 유지(깊이 $d=0, 1, 2$ 전체 불변 Revision이 모두 뱅크에 참여!).

### 2.4 Phase D — 완전 내생적 탐구 엔진 (`KRC_Endogenous_Inquiry`, `block_count` 스케줄 0%)
**인간이 지정한 `block_count % k` 전환 규칙을 완전히 제거한다.**
매 블록 후보 행동 집합 $\mathcal{A}_{\text{cand}}$ ($M=12$)에 대해 4종의 연속 내부 인식 신호를 계산한다:
- $S_{\text{comp}}(a) = \|\hat{\mu}^{(1)}(a) - \hat{\mu}^{(2)}(a)\|_2^2$ (경쟁 설명 분기 불일치)
- $S_{\text{falsify}}(a) = \max_{k \in \text{Prov}} c_k(a)\,(\hat{r}_{\text{unexp}}(a) + S_{\text{comp}}(a))$ (미인증 Revision 반증 가능성)
- $S_{\text{scope}}(a) = \max_{k \in \text{Cert}} 4 c_k(a)(1 - c_k(a)) \|F_k(a)\|_2$ (적용 범위 경계 불확실성)
- $S_{\text{struct}}(a) = (1 - \max_{k \in \text{Cert}} c_k(a))\,\hat{r}_{\text{unexp}}(a)$ (미설명 신규 구조 탐색)

각 신호 $s$는 **온라인 경험적 학습 진전(Online Empirical Learning Progress, ELP)** 가중치 $w_s$를 갖는다(직전 블록에서 해당 신호로 행동을 선택한 직후 관측된 검증 NLL 감소량 $\Delta\text{ValNLL}_b$의 이동평균으로 내생적 갱신 — **엄격한 베이지안 EIG가 아니므로 `Online Disagreement + ELP Utility`로 정직하게 명명!**):
$$V_s = w_s \cdot \max_{a \in \mathcal{A}_{\text{cand}}}\!\big(S_s(a) - \eta_{\text{noise}}\hat{\sigma}^2(a)\big), \qquad s^* = \arg\max_s V_s$$
가장 큰 순 내생적 인식 가치 $V_s$를 갖는 미해결 문제가 자동으로 현재 블록의 비언어적 탐구 목표 $Q_b = (s^*, V_{s^*})$가 되며, 해당 목표의 점수 + 최근 행동 거리 반발 다양성($+0.18\,d_{\min}$) + Anti-Noisy-TV($-\eta_{\text{noise}}\hat{\sigma}^2$)에 대한 Boltzmann 샘플링으로 행동을 선택해 **질문 → 행동 → 관측 → 반례 수정/신규 Revision 창조 → 후속 질문**의 완전 폐루프를 구동한다.
