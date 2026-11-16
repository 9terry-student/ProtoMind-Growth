# ProtoMind Antigravity 과학 연구 보고서 (Cycles 1~4 및 `H-V011` 설계)

- **기준 과학 커밋**: `a5c971381e0a0c7b96fd01cae72beb06d9ac5efa` (Track B Origin v0.10.1 Blind Compositional Generalization)
- **누적 검증 사이클**: **4 사이클** (`completed_cycles = 4`, `ResearchMemory` 리비전 `revision-000005.json`)
- **핵심 의의**: Cycles 1~3에서 규명된 국면 혼합 간섭(`0/30 -> 25/30`) 및 활성 표본 고갈(`zero_active_fit_reg=6`, `hold_reg_support_ok=4/35`) 병목에 이어, Cycle 4에서는 실제 Live AI 서브에이전트들이 Oracle-free 미라벨 궤적에서 비지도 변화점 탐지 전제조건(`H-V011-CHANGEPOINT-PREREQ`)을 검증하고 정직하게 `FALSIFIED` 판정을 내림으로써 `H-V011-REGIME-CHANGEPOINT-ARCH`의 핵심 설계 제약을 실증적으로 도출하였다.

---

## 1. 사이클별 실측 결과 요약

| Cycle | ID | Provenance | Port | 핵심 실측 수치 | 판정 (`Critic` / `Reviewer`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `ag-e3615165f9b14785` | `DETERMINISTIC_SCRIPTED_BACKEND` | `v101_event_summary_v1` | `50` runs, `eligible=9`, `successes=0`, `gate_events=1544`, `missing_spec=1433` (`92.8%`), `gate_approved=34` (전부 `old`) | `VERIFIED_DIAGNOSTIC` |
| **2** | `ag-1528eb40fa3d4a7a` | `DETERMINISTIC_SCRIPTED_BACKEND` | `v101_regime_interference_v1` | 비-`old` 30개 중: Pooled `0/30` (중앙값 오차 `0.763213`) vs 단일 활성국면 분리 **`25/30`** (중앙값 오차 `0.008745`, 기울기 비율 `0.962911`) | `VERIFIED_DIAGNOSTIC` |
| **3** | `ag-f39315869a994758` | `DETERMINISTIC_SCRIPTED_BACKEND` | `v101_support_planning_v1` | `fit_reg_support_ok=21/35`, **`zero_active_fit_reg=6`**, `hold_reg_support_ok=4/35`, `oracle_eligible_successes=9/9` vs `learner_eligible_successes=0/9` (`mean_eligible_oracle_gap=1.635495`) | `VERIFIED_DIAGNOSTIC` |
| **4** | `ag-ceb017526e634a5b` | **`LIVE_ANTIGRAVITY_AI_SUBAGENT`** | `v101_unlabeled_trace_diagnostic_v1` | 5 runs (`720` eps, oracle 0건): 예측 `[ [], [], [], [], [55] ]` (`mean_detected=0.2`, `MSE=0.01758284`, `peak_shift=3.350277`). Post-hoc vs `[16,48,80,112,128]`: **`TP=0, FP=1, FN=25, F1=0.0`** | Reviewer `VERIFIED_DIAGNOSTIC` / Critic **`FALSIFIED`** |

---

## 2. Cycle 4 심층 해석: 왜 global trimmed RLS-CUSUM은 실패(FALSIFIED)했는가?

Live `pm-ag-executor`와 `pm-ag-reviewer`는 oracle 라벨과 하드코딩된 경계 `(16, 48, 80, 112, 128)`을 완전히 차단한 상태에서 인과적 액션별 RLS + 바닥 75% 절사 NRMSE(`trim_frac=0.75`) + 단방향 CUSUM 탐지기를 구현·독립 검증(`executor_sha == reviewer_sha`)하였다. 그러나 Post-hoc 평가 결과 `F1 = 0.0`으로 사전 등록된 반증 기준에 의해 엄격히 **`FALSIFIED`** 판정되었다.

Live `pm-ag-critic`이 도출한 3대 수학적·과학적 원인은 다음과 같다:

1. **희소 조건부 게이팅 신호의 상위 꼬리 삭제 (`trim_frac=0.75`)**: v0.10.1의 국면 변화는 에피소드 내 모든 스텝을 균일하게 바꾸지 않고, 특정 상태 조건(`u > th`)이 만족되는 소수 스텝(`<=25%`)에서만 활성 관계가 발현된다. `trim_frac=0.75`가 오차 상위 `25%` 꼬리를 버리면서 정작 국면 전환 신호가 CUSUM에 도달하기 전에 소거되었다.
2. **선형 `[1]+s_t` 모델 오지정 바닥 잡음과 느린 RLS (`lam_seg=0.998`)**: 비선형/조건부 전이 잔차(`MSE=0.01758284`)가 기준 분산 `dim_var`와 `MAD`를 키웠고(`peak_shift_score=3.350277` < `cusum_thresh=5.5`), 단방향 상승 CUSUM(`m_r > m_l`)은 오차가 감소하거나 분산이 유지되는 종료 전이(`ABC -> old` 등)에 구조적으로 무감각하다.
3. **`H-V011-REGIME-CHANGEPOINT-ARCH`에 대한 직접적 이론 수정**: 차기 아키텍처는 **절대 전역·절사 평균 잔차 기반 변화점 탐지기에 의존해서는 안 된다.** 대신 **(a) 상위 꼬리(`90th/95th` 분위수, `top-k%`·최대 놀람도) 기반 극단값 통계**, **(b) 양방향 이표본 슬라이딩 윈도우 분포/기울기 발산(`||beta_right - beta_left||`)**, **(c) 상태-행동 조건부 슬라이스 이상치 탐지**를 채택해야 한다.

---

## 3. 후속 연구 제안 (`WAIT_AUTHORITY`)

1. **승인 범위 내 즉시 후속 실험 (CPU-only Diagnostic)**: `v101_unlabeled_trace_diagnostic_v2`를 신설하여 상위 꼬리 통계, 양방향 슬라이딩 윈도우 발산, 상태-조건부 슬라이스 탐지기, 그리고 무작위/주기 분할 대조군을 비교 검증(캘리브레이션 run 1~2 vs 홀드아웃 run 3~5).
2. **신규 아키텍처 프로토콜 (`H-V011-REGIME-CHANGEPOINT-ARCH`, `WAIT_AUTHORITY`)**: 상세 gradient ownership(`sgd_head` 한정 vs `model0.pt` `torch.no_grad()` 동결), 6대 필수 역량(Zero-Oracle), v0.10.1 시드 재사용 전면 금지 및 신규 blind 확인 시드 분리 규약은 [H-V011-REGIME-CHANGEPOINT-ARCH_PROTOCOL.md](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/docs/H-V011-REGIME-CHANGEPOINT-ARCH_PROTOCOL.md)에 동결 보존되어 있으며 사용자의 명시적 승인 전까지 학습 실행을 엄격히 보류한다.
