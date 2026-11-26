# ProtoMind Next — MC-JEPA 연구 방향 및 통합 생애 학습 계약 초안
2026-11-26 KST | USER-DIRECTED 방향 + PROPOSAL 알고리즘 | NOT_IMPLEMENTED / NOT_EXECUTED

## 0. 출처와 지위
- 사용자 제공 「ProtoMind Next — MC-JEPA 핵심 학습 메커니즘 심화 및 통합 알고리즘 설계 요청」 1,068행, SHA-256 4fab453e40485f65bdaef114c86448c9edca36c78da4c561d8f724161d82cab7 (2026-11-26 대화). 개발 지시서 전체를 복제하지 않고 장기 연구 결정 및 실행 계약만 기록한다.
- 상위 문서: [Stage 0 연구 방향](PM_NEXT_000_RESEARCH_DIRECTION_KO.md), [장기 마스터플랜](../PROTOMIND_LONG_TERM_MASTER_PLAN.md), [Drive 헌장 P01–P18](https://docs.google.com/document/d/1u1a_04Op3pdXovUbcjeN4U3ntdZnZyIk/edit).
- 기준 Next HEAD feb3ee5a0a31a933f60f167958818de8c4152b04. 기존 문서·코드·확인 데이터·원장·체크포인트는 수정하지 않는다. Track A/B, P18 Core, AI-Edison, ContraMamba, N-K, Q, SC의 증거는 보존하되 모델 상태는 혼합하지 않는다.
- 본 문서의 사용자 결정은 후속 Next 설계에 적용한다. 수학식, 모델 크기, 초기 기억 규약, 실행 예산, 실험 조건은 연구자 제안이며 사용자 승인 전 확정 구현 계약이 아니다. MC-001의 실제 구현 및 실행은 이 커밋의 범위 밖이다.

## 1. USER-DIRECTED — 장기적으로 유지할 방향
1. Future Knowledge Construction, P01–P18 유지. P17의 내부 형성 과정 인과 분석과 P18의 과학적 발견은 독립적인 최상위 목적이다.
2. 가설과 아키텍처 설계는 과감하게, 결과 해석과 반증은 엄밀하게. 작은 모델에서 강한 가설을 시험한다. 학습 자유도를 기존 손실 가중치·학습률·잔차 혼합으로 축소하지 않는다. 개별 기제의 끝없는 순차 검증 대신 최소 통합 순환부터 구현하고 경로별 ablation을 수행한다.
3. MC-JEPA의 전체 방향을 잠정 유지: JEPA 기반 비언어적 세계 표현, 내부 Fast Memory, 외부 Slow Memory, 지속적 parametric knowledge, 통합 Meta-learning, 추론·능동 탐구·재귀 성장. 반드시 별도 모듈일 필요는 없다.
4. Fast Memory의 실제 내부 표현을 별도 개념 추출 없이 직접 snapshot으로 저장·인출하는 방향을 우선 실험한다. 저장 자체와 지식의 기능적 가치는 별도 판정. 이후 필요할 때 압축·추출·선택·통합을 연구한다.
5. DiscoRL의 후속 성과 기반 목표 발견을 적극적으로 활용한다. 완전 자유로운 연속 latent target, 기억 조건부 target, anchored nonlinear target, 관계적 갱신, learned plasticity를 비교한다. 관계적 잔차 방식은 경쟁 후보로 보존하며 유일한 해법으로 고정하지 않는다.
6. eta는 생애 동안 계승·갱신하는 조건을 연구한다. 고정 규칙, 외부 메타훈련 규칙, 자체 경험으로 형성한 고정 규칙, 지속적 규칙을 구분한다. 새 환경에 대한 실제 학습 능력 전이가 검증되어야 한다.
7. 잠재공간 형성과 기능적 기하학을 연구한다. 선형성, 고정 좌표, 세포·Router·그래프·명시적 추가/수정/삭제는 필수 목표나 알고리즘이 아니다. ContraMamba의 matched intervention, functional equivalence, optimization bypass 분석법을 활용하되 특정 부분공간을 이식하지 않는다.
8. 지식의 재귀 성장은 JEPA/fast/slow/meta의 순환이 실제로 만드는 기능적 현상으로 연구한다. K1→K2→K3의 형성 시점 개입, 내용 치환·차단·복원·sham, replay·가중치 승계 대조를 유지한다.
9. 인간 지식·정답 계수·숨은 상태·LLM 가설의 Core 사전 주입 금지. 제공한 수치 도구·학습 원리·목적·검증 인터페이스는 선험 구조로 명시한다. 실제 관측, 상상, 형식적 증명, 외부 주장의 출처를 분리한다.

## 2. EVIDENCE / OPEN — 이전 연구의 경계
- N-L-001의 제한된 latent residual/시간범위/학습률 메타규칙에서 독립적인 이득을 확인하지 못했다는 기존 분석을 보존한다. 비영 meta-gradient는 효용의 증거가 아니다. 제한된 출력, 짧은 전개, 경험 분포, 목적함수, optimizer bypass 등은 경쟁 설명으로 남으며 각각의 원인 효과는 아직 식별되지 않았다. 이번에는 N-L 원시 ZIP을 새로 재검산하지 않았다.
- SC-001-GATE의 로컬 diagnostic.json 재확인: 1,670 params, 4개 root의 CPU 실행, 동일 norm 0.02의 갱신 방향 변화 12.367071555°, 3단계 meta AD/FD 차이 3.80455e-13. 사람 작성 측정식 기제 시험과 단일 환경 후보 생성이지 자율 계산 발견·재귀 성장의 확증이 아니다.
- N-K의 구조 분할/선택/통합 결과는 역사적 증거다. 명시적 편집이 필수라는 결론도, 전체 메타학습의 반증도 아니다.
- 원전: [DiscoRL](https://www.nature.com/articles/s41586-025-09761-x) — population/다환경 후속 성과를 통한 정책 및 예측 갱신 규칙 발견; 단일 Core의 지속적인 비지도 메타학습과는 별개. [LeJEPA](https://arxiv.org/abs/2511.08544) — SIGReg와 잠재 예측, 원본은 teacher/stop-gradient를 요구하지 않는다. [Metz et al.](https://arxiv.org/abs/1804.00222) — 후속 과제 효용을 통한 비지도 갱신 규칙의 선례. 이번 제안의 신규성·우월성은 미확인.

## 3. PROPOSAL — 기억 조건부 자유 잠재 목표 발견 (MC-001)
전체 아키텍처를 다시 명명하지 않는다. 우선 가설은 Memory-Conditioned Latent Target Discovery이다. A의 실제 경험에서 생성된 latent 목표를 통해 theta를 학습하고, B의 실제 이후 성과로 eta를 학습한다. eta가 R alpha 형태의 잔차 선형공간에 제한되지 않도록 전체 d차원 target을 직접 출력한다. 비교군은 고정 목표, LR/weight, R alpha, anchor+nonlinear delta, learned loss/plasticity. 후자는 확장 후보이지 최초 필수 모듈이 아니다.

### 3.1 상태 및 실행
S = (z,m,theta,M,eta,omega_theta,omega_eta,RNG,version,history). z: 현재 잠재 상태, m: Fast Memory, theta: encoder/predictor/recurrent/read/query/obs-head, M: 외부 snapshot, eta: temporal meta network와 meta retrieval, omega: 두 optimizer 상태. 초기 M은 비고 theta/eta는 무작위. 고정 공통 bootstrap을 사용한다면 모든 군에 동일 제공하고 별도 계상한다.
- o,a: scalar; d=16, m=16, hidden=32. 초기 관측 범위는 -31..31 정수, 행동 -7..7 제안. categorical observation head 63 logits, NLL. 범위·경계·누적 오차를 환경 계약에서 사전 고정한다.
- e=E0_theta(o); q=Q_theta(e,m_prev,a_prev); r=Read_theta(q,M); m=GRU_theta([e,a_prev,r],m_prev); z=E1_theta([e,m,r]). Query는 읽기 이전의 정보만 이용한다.
- 학습 가능한 read: snapshot v_i=m_i, keys k_i=K_theta(v_i), scores=q·k_i/sqrt(d), weights=softmax(scores), r=sum_i weights_i V_theta(v_i). 최초 M<=256, 전체 attention(빈 M이면 r=0, mask). eta는 독립 query/key/value로 같은 M에서 학습용 r_eta를 읽는다. 핵심 비교군에서 theta의 추론용 read는 그대로, eta 경로만 차단 가능하게 한다.
- 실제 행동 a 이전에 p(o_next|h,a)=softmax(D_theta(F_theta(z,m,r,a)))를 기록한다. 다단계 predictor는 미래 관측 없이 action sequence로 latent 및 imagined recurrent state를 전개한다. 실제 posterior 갱신과 가상 rollout은 별도 상태를 사용한다.
- first read는 pre-encoding, final latent는 read 이후 형성. 실제 환경 step의 반환을 예측 입력으로 사용하지 않는다.

### 3.2 Snapshot 직접 저장
최초 구현은 고정 간격 실제 posterior m 전체를 FP32 detached clone으로 저장. record=(m, representation_version, episode/time, observed-prefix reference, prior-memory/version/read context, provenance=CORE_GENERATED_FROM_REAL, optional z). memory budget=256 FIFO; 정답 ID/환경 유형/hidden state 없음. 관측 이력과 읽기 context의 보존은 감사/재인코딩 용도이며 replay/재인코딩 군 이외에는 학습 입력으로 사용하지 않는다.
- 첫 실험은 A/B 학습 interval 동안 M을 고정한다. B scoring 후 theta+로 재구성한 실제 posterior snapshot을 commit; B 관측 전에 B snapshot을 기록/인출하지 않는다. 읽기 당시 m을 버전 태그 없이 새로운 latent로 간주하지 않는다.
- A/ B 각각 후속 경험으로부터 생성된 상태의 직접 저장을 우선. 실제 prefix 및 당시 memory view가 충분히 보존되어야 exact reconstruction 가능; 재구성시 현재 인코더로 얻는 상태는 원래 snapshot과 동일하다고 가정하지 않는다.
- direct read(learned adapter 포함) vs raw replay vs z snapshot vs m snapshot vs re-encode/learned alignment 비교. raw history/archived model 및 audit 저장 비용도 계산한다. 정렬의 성공은 좌표 거리 외에 행동 예측·학습 효과로 확인한다. 내부 상상 상태를 보존할 때 provenance=IMAGINED, 독립 실증과 구분(최초 미구현).

### 3.3 자유 목표와 미분 경계
각 block j 시작의 theta0를 frozen snapshot bar_theta로 복사. A를 실제로 수집한 뒤 고정 bar_theta로 posterior Z, 사전 action-conditional 예측 Zhat, m, 경험 및 기존 memory snapshot을 계산. target at (t,k)에는 t+k까지 공개된 A만 사용. horizon k=1,2,4, 경계 넘어 B를 target으로 쓰지 않는다.
meta context u=GRU_eta([sg(Z),sg(Zhat),sg(m),r_eta,observed o/a/error,k,inner step i]); r_eta=Read_eta(M,u_pre). ztilde=W_eta u+b_eta (d outputs, unrestricted linear output; R alpha span 제약 없음). eta input의 frozen reference는 theta_i에 독립, eta의 recurrent/attention/target graph는 detach하지 않는다. anchored 대안 ztilde=sg(Z)+Delta_eta(u), relation 대안 R alpha. A reference는 inner 3 step에서 동결하므로 finite difference는 동일 reference를 사용한다. eta를 바꿀 때 target 및 meta attention은 다시 계산한다.
L_i = mean_{t,k} ||F_{theta_i}^{(k)}(h_t,a)-ztilde_eta||²/d + lambda_obs*NLL_A(theta_i) + lambda_reg*Reg(Z_theta_i). 관측 head 및 encoder/predictor/recurrent/read/query는 공통 NLL 및 latent 경로로 학습; 고정 target baseline도 같은 NLL/reg를 제공한다. Reg는 공통 사전 동결 SIGReg 또는 간단한 variance/covariance 정규화 후보; SIGReg와 단순 대안은 혼동하지 않는다. lambda 값은 dev 계약에서 확정; 원시 target의 norm/variance, rank, gradient norm, collapse 측정. norm clip은 공통 안정성 규약, 모델의 발견이 아니다.
theta_{i+1}=theta_i-alpha*v_i; v_i=mu*v_{i-1}+grad_{theta_i}L_i. momentum은 실제 persistent state이며 functional inner update에서 미분 가능하게 전개. 초기 theta0와 v_{-1}는 이전 block의 detach된 상태. eta graph는 3 step 동안 유지(create_graph=True). inner gradient는 theta만 대상으로 한다. ztilde 전체 detach 금지. frozen teacher는 매 block 시작 복사; 원본 LeJEPA의 동일 구현이라고 부르지 않는다.
L_outer = mean NLL_B(theta_K(eta); M_j, 실제 B history/actions). B에서 실제 예측이 공개 전 이루어졌음을 기록. B는 meta-training 자료이며 독립 확인 자료가 아니다. B 동안 theta_K 고정, memory view M_j 고정; 실제 행동은 detach된 배포 복사본으로 수행. 외부에서 수집한 동일 B를 graph 있는 theta_K로 다시 전개하여 NLL과 meta-gradient 계산. 초기에는 모든 군에 같은 외생 행동 sequence, 정책 및 환경 step에 대한 미분 없음. B의 이전 관측은 이후 B 예측의 문맥에만 사용한다.
eta+=Adam(eta,grad_eta L_outer,omega_eta); theta+=detach(theta_K), omega_theta+=detach(v_K); eta/omega_eta 지속. B는 이 block theta inner 학습에 사용하지 않으며 이후 replay 조건에서만 사용 가능; 모든 군의 경험 비용에 포함. end block에서 graph 절단. A/B 채택 지표와 독립 D를 구분한다. meta credit의 3-step truncation 한계를 명시한다.
Exact meta-gradient: P_i=d theta_i/d eta, V_i=d v_i/d eta. V_i=mu V_{i-1}+H_{theta theta} L_i P_i+partial_eta grad_theta L_i; P_{i+1}=P_i-alpha V_i. P_0=V_{-1}=0. L_outer gradient=P_K^T grad_theta L_outer (최초 eta가 직접 B inference에 참여하지 않을 때). B inference에 eta가 참여하는 확장은 direct term을 분리 평가한다.
새로운 방향: ||(I-P_R)(ztilde-Zhat)|| 및 matched step norm/기능 변화 보고. span 외 성분과 비영 meta-gradient만으로 유용성을 주장하지 않는다. Direct meta target은 좌표 의존성 가능; 동일 기능 회전/재초기화·다른 world 구조에서 검증. R alpha 직교 등변은 목표만 보장하며 전체 optimizer까지 보장하지 않는다.

### 3.4 생애 루프 (구현 계약 초안)
for block j:
  freeze reference=clone(theta), memory_view=immutable(M), start_state
  acquire A with real prequential predictions and matched actions
  build reference features from observed A only
  functional theta_i,velocity_i = 3 inner steps on A; preserve eta graph
  deploy detached theta_K; reconstruct fast state from actual context under theta_K (no future B)
  collect B with real predictions before observations, frozen theta_K and memory_view
  differentiable replay of same B prefix/actions under theta_K; compute observation NLL
  compute exact grad_eta through inner steps; update eta optimizer (unless frozen control)
  commit theta_K/velocity and eta/optimizer; detach graphs
  reconstruct actual A/B posterior under committed theta, using memory_view and valid observed prefixes
  append detached m snapshots with version and audit metadata; FIFO cap
  keep last real posterior or replay under committed theta when needed; reset m only at true episode boundary
  carry theta, eta, M, optimizer, RNG, version, histories; save checkpoint
  next block
Independent D is held outside all meta/inner training, memory writes and model selection. On evaluation, reset fast state only by contract; do not train unless explicit adaptation split.
Potential issue: reconstructing A/B under updated theta uses A training evidence; all snapshots are labeled post-adaptation, not predictions made before observation. Keep pre-update snapshot as comparison. At boundary history may include previously observed B but no future. Checkpoint includes actual env state/RNG for continuation, stored memory versions, optimizer, exact branch point and both observation logs; audit archive is not accessible to Core.

## 4. 최초 실험 제안 — 단일 통합 prototype의 경로별 비교
Core size proposal d=m=16, hidden=32, meta GRU32, M=256, k=1,2,4, inner K=3; 2+ structurally distinct learnable scalar generators and null/incompatible transfer, real action interface, fixed exogenous data for learning comparison. Same action/experience budgets, same core parameter initialization paired by root, memory capacity and additional computation accounted. T4×2 independent jobs, CPU small env and audit. Actual duration/parameter count not measured. No GPU run in this commit.
Priority arms:
- F: fixed latent target, no memory
- D: free direct target, no memory, persistent eta
- M: fixed target, direct Fast snapshot in forward
- MD: same memory forward + direct target, meta read enabled, persistent eta
- MD-no-meta-read: same forward read and meta parameter capacity, blocked or sham eta memory input; isolates content path
- MD-frozen: same own-experience meta warm-up, then eta frozen vs persistent; same theta, M and optimizers at branch.
- R: R alpha and LR/weight controls (same total evidence); anchor+nonlinear as matched target alternative; raw replay and observation-direct models for competing explanation. Do not run every factorial combination initially.
Primary A: independent observation NLL/learning curve and controlled action contrast; meta memory interaction and downstream effects beyond score. Primary B: MD vs no-meta-read, correct/unrelated/incompatible snapshot replacement, no parent, restore, sham, same raw replay and weight carry. Intervention during acquisition only; independently evaluate child with parent absent vs inference-only. Hold theta initialization, eta, m, RNG, actions, compute constant when testing content. For K2→K3 hold direct K1 exposure constant; if cannot isolate, report total effect only. Snapshot counts/calls not knowledge claim.
Persistent meta transfer: freeze earlier/later eta, reset matched theta/optimizer, equal memory or no memory, same new world A/B, evaluate after fixed adaptation. Compare frozen same-experience branch to persistent on both familiar/new generators and unrelated/null. Separate Cold Start initial life from Accumulated Knowledge and externally initialized arms.
P17: reference selection from dev only; Jacobian functional subspaces, matched norm/rank random control, block/swap/restore, inference vs learning intervention, functional bypass. Measure rollout NLL, action-specific effect, retention, empirical latent rank/variance, fit/test linear recovery evaluator-only, memory read usage and actual causal effect. Do not protect coordinates just because previously useful. P18 six axes independently assessed; active inquiry, formal theorem creation, unrestricted tool discovery, actual K1→K2→K3, generalized reasoning and self-created update algorithm remain unimplemented/unverified.
Minimum gate before GPU: direct target outside R span on diagnostic, exact meta finite difference through K=3, eta read gradient, no future observations, detached snapshot immutable, memory empty/restore, identical initial prediction for meta-only swap, checkpoint resume, common NLL/reg, no D access. Gate success is mechanism execution only.
Statistical contract: first small dev roots, paired per-root estimates and costs, no pseudo-replication of overlapping windows. Predefine meaningful improvement/retention bounds, power and separate structural confirmation before confirmation execution. Distinguish NOT_EXECUTED, MECHANISM_PASS, SUPPORTED_DEV, FALSIFIED_DEV, INCONCLUSIVE; no superiority inferred from gate. Repeated independent failure of the same hypothesis prompts mechanism reconsideration, not per-world thresholds. A small baseline loss alone is not global refutation (P12).

## 5. OPEN — remaining decisions
- Exact initial core topology, SIGReg vs variance/covariance, optimizer/lambda values, A/B lengths and independent generators require pre-run freeze.
- Learned writing/eviction, alignment beyond direct read, learned plasticity beyond target, credit through discrete retrieval/actions, active inquiry, formal proof and autonomous reasoning operators remain research questions.
- Persistent eta may overfit recent worlds; no infinite self-improvement claim. Fixed historical memory may be stale; direct storage is an explicit falsifiable candidate.
- This is an algorithm proposal and direction record, not code, execution evidence, charter revision, or an approval to merge tracks. Existing branch and Drive originals unchanged except this new Next document.
