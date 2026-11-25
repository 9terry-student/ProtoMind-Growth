# H-B-INQUIRY-021 사전 독립 감사 보고서 (`PRIOR_AUDIT_021_KO`)

- **감사 대상 연구:** `H-B-INQUIRY-021` (*Experience-Driven Operator Invention, Compositional Program Synthesis & Theory Genealogy*)
- **기준 사전 고정 커밋:** `a691c9557fcec9eadedfdef29542766eff6d2f78`
- **기준 최종 결과 커밋:** `b3c3ff1d78a18b5fb9f36af846d2813e7e63e0a1`
- **기존 판정 보존:** `DEVELOPMENT_INCONCLUSIVE` (`P_A`·`P_S` 통과, `P_B`·`P_C` 미충족; 공식 확증 시드 추출 `0` / 실행 `0`; `v0.10.9` 확증 자산 및 `v0.10.10 HOLD` 무변경)
- **감사 일시:** `2026-11-25` (KST)

> 본 감사는 `021`의 원시 결과·계약·과학적 판정을 사후 수정하지 않고 그대로 보존하면서, `021` 실제 구현 코드(`inquiry_021/dsl.py`, `synth.py`, `policy.py`, `world.py`, `evaluate.py`)와 원시 평가 자료(`evaluation.json`)를 직접 대조하여 `H-B-INQUIRY-022`에서 교정해야 할 14개 구조적·통계적·인과적 한계를 명시한다.

---

## 1. 021 코드·원시 자료 대조 감사 결과 (14개 항목)

### (1) 외부 설계 잔차 생성 템플릿과 무사전 발명 주장의 구분
- **코드 대조:** `inquiry_021/synth.py:78-85`의 `_counterexample_flip_ast(p_ast, r_ast)`는 `and(not(and(P, R)), not(and(not(P), not(R))))`(정확히 `XOR(P, R)`)이며, `_counterexample_union_ast(p_ast, r_ast)`는 `not(and(not(P), not(R)))`(정확히 `OR(P, R)`), 그리고 `synth.py:271`의 `("if", r_ast, ("not", p_ast), p_ast)` 역시 대수적으로 `XOR(P, R)`과 동치다.
- **감사 결론:** Core 초기 라이브러리에 `XOR`/`OR` 이름이나 연산자 엔트리를 사전 탑재하지 않은 것은 사실이나, **반례 수정 생성기가 `XOR`/`OR` 생성 템플릿을 외부 설계 선험으로 포함**하고 있었다. `022`에서는 이를 `EXTERNAL_RESIDUAL_TEMPLATE_PRIOR`로 명시 분류하고, 해당 템플릿을 완전히 제거한 일반 `{not, and, if}` 합성군(`LIBRARY-NO-RESIDUAL-TEMPLATE`)과 직교 비교한다.

### (2) 단일 세계 하위 표현 추출과 복수 세계 anti-unification의 구분
- **코드 대조:** `inquiry_021/synth.py:327-354`의 `extract_and_register_operators(best_ast, ...)`는 단일 세계의 최선 AST 하나에서 `collect_subexpressions`로 하위 트리를 추출할 뿐, 서로 다른 두 세계의 프로그램을 비교해 최소 일반화(LGG)를 구하는 복수 세계 anti-unification을 수행하지 않는다.
- **감사 결론:** `022`에서는 복수 세계 프로그램 쌍에 대한 **실제 구조 비교 및 Plotkin anti-unification(`anti_unify_asts`)**을 독립 생성 경로로 구현하고, 단일 세계 하위 추출 절제(`LIBRARY-NO-EXTRACTION`) 및 복수 세계 추상화 절제(`LIBRARY-NO-CROSS-WORLD-ABSTRACTION`)로 각 기여를 분리 검증한다.

### (3) 생성 원인의 사후 분류(post-hoc labeling) 문제
- **코드 대조:** `inquiry_021/synth.py:345`에서 `cause = "multilayer_composition" if parents else ("counterexample_repair" if sub[0] in ("if", "and", "not") and ast_nodes(sub) >= 6 else "subexpr_abstraction")`로, 실제 생성 이력이 아니라 **최종 AST의 형태와 노드 크기만으로 생성 원인을 사후 추측**했다.
- **감사 결론:** `022`에서는 모든 후보 AST가 생성되는 순간 불변 생성 이벤트(`event_id`, `generator_path`, `parent_event_ids`, `parent_ops`, `world_idx`, `n_obs_at_creation`, `eval_cost_at_creation`)를 기록하며, 사후 형태 분류를 전면 폐지한다.

### (4) W3 연산자 승격의 독립 검증 부재
- **코드 대조:** `inquiry_021/policy.py:279-292`에서 W3 승격(`promote`)은 동일한 W3 학습 관측(`self.w3_obs`)에서 계산된 `best_gain_vs_null`과 재사용 세계 수(`n_worlds >= 2`)만으로 결정됐다.
- **감사 결론:** 학습 자료 적합도에 근거한 승격은 **독립 검증된 개념 승격이 아니다**. `022`에서는 합성·모수 적합용 자료와 **엄격히 분리된 순차 예측/홀드아웃 검증 자료**에서 비호출 대조 프로그램 및 NULL을 모두 상회하는 독립 검증 이득이 확인된 연산자만 `VERIFIED_OP`로 승격한다.

### (5) 동일 상한 하 누적 평가 비용 비대칭
- **원시 자료 대조 (`inquiry_021_delivery/development-01/evaluation.json`, `pos12` 12체인 평균):**
  - `LIBRARY-GROWTH`: W3 평균 `310.50`, **W1+W2+W3 누적 평균 `784.25`**
  - `FIXED-BASE` / `COMPRESSION-ONLY`: W3 평균 `147.08`, 누적 `147.08`
  - `NO-OPERATOR-REUSE`: W3 평균 `155.67`, 누적 `155.67`
  - `FIXED-LARGE`: W3 평균 `402.33`, 누적 `402.33`
  - `STRONG-PROGRAM-SYNTHESIS`: W3 평균 `419.83`, 누적 `419.83`
  - `RANDOM-MACRO`: W3 평균 `308.42`, 누적 `308.42`
- **감사 결론:** `LIBRARY-GROWTH`는 W1·W2 학습 비용까지 포함한 누적 평가 수(`784.25`)가 `FIXED-LARGE`(`402.33`) 및 `STRONG-PROGRAM-SYNTHESIS`(`419.83`)의 약 1.9배였다. `022`에서는 `FIXED-STRONG`에 `LIBRARY-VERIFIED`의 **전체 W1+W2+W3 누적 평가 수 이상**의 W3 예산(`1,200` evals)과 동일한 생성 연산자를 부여하고, 생성 후보 수·실행 AST 수·손실/잔차 평가 수·중복 제거·인라인/호출 비용·상쇄 세계 수(amortization)를 전수 계측한다.

### (6) `P_A` 대조군 간 반례 합성 허용 여부 혼재
- **코드 대조:** `inquiry_021/policy.py:239-271`에서 `FIXED-BASE`, `FIXED-LARGE`, `COMPRESSION-ONLY`는 `allow_ce_repair=False`였고, `LIBRARY-GROWTH`, `NO-OPERATOR-REUSE`, `RANDOM-MACRO`, `STRONG-PROGRAM-SYNTHESIS`는 `allow_ce_repair=True`였다.
- **감사 결론:** 라이브러리 유무와 잔차 합성 유무가 일부 대조군에서 동시에 달라졌다. `022`에서는 생성기 설정을 직교 분리하여 단일 메커니즘 절제만 인과 절제로 해석한다.

### (7) `force_allow_size=True` 구조 크기 상한 예외
- **코드 대조:** `inquiry_021/synth.py:123, 128, 268-277`에서 `allow_ce_repair=True` 경로가 `force_allow_size=True`로 `max_nodes` 상한을 우회했다.
- **감사 결론:** 고정 문법군과 신규 연산군 간 실질 구조 제약이 비대칭이었다. `022`에서는 `force_allow_size` 예외를 전면 제거하고 모든 정책에 동일한 `max_nodes` 상한을 강제한다.

### (8) `INLINE-EQUIVALENT`의 캐시된 `mask64` 의존 경로
- **코드 대조:** `inquiry_021/policy.py:259-263, 389-393`에서 `predict_from_synth(s_lg, None, override_ast_list=inlined_cands)`를 호출할 때 `lib=None`을 전달했고, `synth.py:308`의 `use_m64 = eval_mask64(ast, lib) if lib is not None else m64` 분기로 인해 **인라인 전개된 AST를 실제로 실행하지 않고 원래 캐시된 `m64`를 재사용**했다.
- **감사 결론:** `022`에서는 `INLINE-EQUIVALENT`와 `sham` 검증 시 캐시된 `m64`를 일절 사용하지 않고, 순수 원시 AST(`ast_called_ops == []`)를 독립 실행(`eval_mask64(inlined_ast, lib=None)`)하여 동치성을 검증한다.

### (9) 비동치 치환 생성기의 fallback 및 프로그램 수준 비동치 검증
- **코드 대조:** `inquiry_021/dsl.py:446-449`의 fallback은 `("and", ("arg", 0), ("arg", 1))`을 무조건 반환하여 원래 연산이 이미 `AND`류에 가까울 때 `min_hamming` 조건 위반 가능성이 있으며, 실제 W3 호출 인자 분포에서 **전체 프로그램 출력이 비동치인지**는 확인하지 않았다. (021 원시 감사 결과 실제 치환된 13건의 연산자 해밍 거리는 모두 `16..48 >= 12`였으나, 코드 보장 장치가 미흡했다.)
- **감사 결론:** `022`에서는 fallback까지 포함해 연산자 수준 `hamming >= min_hamming`을 보증하고, 추가로 치환 후 실제 W3 프로그램의 봉인 평가 문맥 출력이 원본 및 부정본 모두와 비동치인지(`program_level_nonequiv_verified`)를 전수 검증한다.

### (10) `run_exp_c_revision_and_w4`의 동일 AST 재등록 문제
- **코드 대조:** `inquiry_021/policy.py:428`에서 `self.lib_growth.revise_operator(oid, self.lib_growth.get_active(oid)["ast"], ...)`로 **기존 연산 AST를 내용 변경 없이 그대로 새 버전으로 등록**했다.
- **감사 결론:** 이는 실제 연산 내용 개정이 아니다. `022`에서는 `revise_operator`가 진리표(`tt_v2 != tt_v1`)와 AST의 실질적 비동치성을 강제 검증하도록 수정하고, 동일 내용의 버전 증가는 거부한다.

### (11) W1 보존의 복사 스냅샷 직접 호출과 자율 재호출의 구분
- **코드 대조:** `inquiry_021/policy.py:433-438`은 W1 종료 시 복사해 둔 `self.w1_snapshot_prog`를 직접 호출해 W1 봉인 예측을 산출했다.
- **감사 결론:** 스냅샷 고정(version pinning)에 의한 무결성 유지와 현재 경험에 기반한 **자율적 과거 지식·버전 선택**은 별개 능력이다. `022`에서는 `w1_pinned_snapshot_ll`과 `w1_autonomous_recall_ll`을 분리 측정한다.

### (12) `STRONG-HIERARCHICAL`의 3축 원시 확률표 재구현 한계
- **코드 대조:** `inquiry_021/policy.py:68-140`의 `_predict_strong_hierarchical`은 3축 원시 확률표(`_learn_3ary_raw_table`)와 단일 축 매핑 기반의 단순화된 계층 풀링 대조이며, `020`의 전체 계층 추론 백본(개념 사후 앙상블·양방향 수정 포함)과 동일하지 않다.
- **감사 결론:** `022`에서는 이를 `STRONG-STRUCTURAL-BASELINE`으로 정직하게 명명하고 020 전체 백본과 동일시하지 않는다.

### (13) 노드 압축률 `85.25%`의 계측 범위
- **코드 대조:** `inquiry_021/evaluate.py:272-274`의 `comp_ratio = 1.0 - sum(lg_nodes)/sum(lg_inl)`은 호출 프로그램 AST와 펼친 AST의 노드 수 비율만 계산하며, 전체 라이브러리 정의·버전·참조·메타데이터 저장 바이트(`mean_library_bytes = 385.3 B`)를 포함한 총압축률이 아니다.
- **감사 결론:** `022`에서는 프로그램 AST 압축률과 **전체 활성 지식 저장량(라이브러리 정의+버전+메타데이터 포함 총 설명 길이)**을 구분 기록한다.

### (14) 시간 계열 결과의 외부 관측 이력 의존 한계
- **코드 대조:** `inquiry_021/world.py:220-224`는 `[s_t, a_t, s_{t-1}, a_{t-1}, y_{t-1}, s_{t-2}]` 6비트 이력을 외부 환경이 구성해 전달하며, `di21-t02`(부분 관측 은닉 상태 `z_{t+1} = z_t ^ a_t`)에서는 `0.6710` LL로 오라클(`0.4918`) 대비 근본 한계를 보였다.
- **감사 결론:** `021` 시간 계열은 외부 관측 이력에 대한 순차 예측이지 자율 잠재 상태 추론이나 폐루프 행동 능력이 아니다. `022`에서는 회귀 및 `023`(*Autonomous Latent-State Formation & Recurrent Operator Discovery*) 준비용으로만 분리 보존한다.

---

## 2. 타 트랙 공유 원장 읽기 전용 점검 (Section 2 & 16)

- 점검 원장:
  - `C:\pm-ag-workspace\workspaces\project-research-status\PROJECT_STATUS_LATEST.md` (SHA-256: `0268b7f30d1a57e9606f65d76a77af4350163b0d6aad0242977f706278c9a10c`)
  - `C:\pm-ag-workspace\workspaces\project-research-status\CROSS_TRACK_RESEARCH_SYNTHESIS.md` (SHA-256: `59add0b847b9f308b3a82b239a8a76e6b6ae4a2310c813ba30e1aa5f265712bd`, 스냅샷 `610b0fb2b6f19ab3ae0c37d4e3914837336f7189878d7968b615bb417e2064ac`)
- 참고한 타 트랙 검증 방법(읽기 전용, 증거 비합산):
  - **AI-Edison / Codex Continuous CPU** (커밋 `75c7df6c745879dcd06389e56a61142c0651a31c`, Rev.165): 실제 참조 표현에 대한 비동치 치환·사용 차단·원본 복원·sham 인과 개입 설계를 참고하여 `022`에서 프로그램 수준 비동치 확인 및 학습/판독 차단 분리로 강화.
  - **P18 Core** (커밋 `60dac056c1ee5c43681c0433990f4f3f85262969`, v8 동결 확증): 경계 반례 단순 무시(마진 가드) 기각 사례와 엄격 revision 보존 원칙을 참고하여 `022` Exp C에서 잡음 가짜 반례와 진짜 비동형 반례의 증거 기반 경쟁을 설계.
- 타 트랙 독립성: P18 Core, AI-Edison 작업트리·자산·결과 무변경, `world_discovery_b/core.py` 및 `001`–`021` 원시 자료 무변경.
