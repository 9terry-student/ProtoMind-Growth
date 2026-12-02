# UFR-002 (03): **NOUS-ESLS** 아키텍처 명세

**NOUS-ESLS (Endogenous Spectral-Structural Learner Synthesis)**는 `G-MIXDOG-02`에서 확인된 OPERA의 4대 병목을 해결하기 위해 OPERA의 손실 10D+4D 분할, 인간 지정 2-블록 판독기, 정적 선형 은행, 미연결 틸트를 근본적으로 재설계한 차세대 아키텍처다.

---

## 1. 핵심 설계 전환: OPERA(UFR-001) → NOUS-ESLS(UFR-002)

| 축 | UFR-001 (`NOUS-OPERA`) | UFR-002 (`NOUS-ESLS`) | 해결 대상 병목 |
| --- | --- | --- | --- |
| **표현 & 학습 사전** | 손실 10D 슬랩 + 4D 혁신 + 인간 지정 `0:10 / 10:14` 2-블록 `Exact-ML` | **무손실 전랭크 표현 + 비지도 정준 혁신 스펙트럼 $(v_j, \lambda_j)$ 기반 연속 좌표-불변 계량 수송 $\Omega(\alpha, \beta)$** (인간 블록 인덱스 `0`) | 병목 A (`s1`, `y_bg` 손실) + 병목 B (외부 블록 지정 제거) |
| **신규 구조 판별** | 잔차 존재 시 고정 후보 추가/검증 | **접공간 직교 결손 판별기 $\Pi_{T_B^\perp}$**: 최적화 미완(`REFINE_EXISTING`) vs 구조 신기성(`SYNTHESIZE_NEW`) 엄밀 분리 | 규칙 6·병목 B (최적화 실패 오인 방지) |
| **자율 학습기 형성** | 고정 선형 연산자 은행 + 연구자 제공 `tanh(x1*x2)` 검증 | **개념세포 대수 기반 자율 합성기**: 발견된 시대별 개념세포 $\{c_1,\dots,c_m\}$로부터 잔차-유도 스크리닝 + 교차적합 Bonferroni e-process로 신규 이질적 학습기(`bilinear c_i⊙c_j`, `gated σ(c_i)·c_j`)를 자율 합성·등록 | 병목 B (고정 후보 선택 → 신규 학습기 형성) + 병목 C (교차 시대 조합) |
| **협력·수정·탐구** | 선형 가중 평균 은행 + 평가 미연결 틸트 | **이질적 예측공간 FFL 협력 + DAG 의존성 그래프 + 능동 EIG 탐구 행동 선택 + 인과적 부모 격리·형제 보존 수정** (모든 구성요소 실경로 직결) | 병목 D (실제 닫힌 루프, 상관 부모 오염 격리) |
| **권한·비용 거버넌스** | 리스 내부 CPU·스텝 권한 원장 | **프로세스 불변 원장 계승 + 리스 외부 사전계산(은행 구축·데이터 준비) CPU 분리 계상** | §8 거버넌스 확장 |

---

## 2. NOUS-ESLS 닫힌 루프 데이터 흐름 (`core/esls_core.py`)

```
관측 스트림 (O_t, A_t)  [ZERO context_ids, ZERO evaluator latents, ZERO y labels]
        │
        ▼
[1] 이질적 개념세포 라이브러리 B_e (선형 / 쌍선형 / 게이트 단위)
    └─ 예측공간 정밀도 가중 협력 (Heterogeneous FFL) → 협력 예측 F_B(O_t, A_t) & 잔차 e_t
       *(감사 한계 D5: 볼록 평균 FFL은 경쟁 전체 모델 융합·대형 오염 격리에 적합하나, 상보적 가법 하위 법칙 결합에서는 공동 가법 릿지 대비 +557.4% 수축 편향 발생)*
        │
        ├──▶ [2] 연속 스펙트럼 계량 수송 (core/spectral_transport.py)
        │        - 비지도 일반화 고유분해 M_innov v_j = λ_j Σ_x v_j (인간 블록 인덱스 0)
        │        - 전랭크 무손실 표현 유지 + GL-불변 연속 사전 Ω(α, β) 자동 형성
        │        - 신규/배경 소표본 학습기가 Ω(α, β)로부터 내재적으로 도출됨
        │
        ├──▶ [3] 접공간 직교 구조 결손 판별 (core/structural_deficit.py)
        │        - e_t = Π_{T_B} e_t (최적화 미완) + Π_{T_B⊥} e_t (구조 신기성)
        │        - Π_{T_B} 우세 → REFINE_EXISTING (거짓 생성 0%)
        │        - Π_{T_B⊥} 우세 → SYNTHESIZE_NEW 트리거
        │
        ├──▶ [4] 자율 개념세포 학습기 합성 (core/learner_synthesis.py)
        │        - 시대별 발견 개념세포 {c_1,...,c_m}의 유계 대수 조합 (c_i⊙c_j, σ(c_i)·c_j, lag Δc_i)
        │        - 잔차 유도 스크리닝 → 독립 검증 분할 Bonferroni e-process (E ≥ M/α)
        │        - 복잡도 매칭 무작위 기저 대비 우위 검증 후 신규 학습기 L_new를 DAG에 승격
        │        - *(감사 한계 D2: 유계 문법 `{*, tanh·}` 내부 법칙(Level 3)에 한정; 문법 외 `|c1|*c2`에서는 RBF 대비 +57.1% 열위)*
        │
        └──▶ [5] 능동 EIG 탐구 및 DAG 인과 수정 (core/dag_revision.py)
                 - 경쟁 가설/후보 세포 간 예측 분산 최대화 행동 A_t* 선택
                 - *(감사 한계 D3: 동일 행동 메뉴 무작위 대조군 대비 -1.15%로 EIG 고유 이득 미입증 — 행동 범위 효과와 분리 필요)*
                 - 합성 세포 실패 자율 감지(`detect_failing_composite_cell`) 후 관측 반사실 기반 부모 인과 귀속
                 - *(감사 한계 D4: 강한 직교 드리프트에서는 능동·수동 모두 고격리(`95.8%`/`100%`)이나, 미세 혼합 오염(`0.8*true+0.6*drift`)에서는 능동 `54.2%` < 수동 `91.7%`로 열위 — 원인 미검증 미해결 과제)*
```

---

## 3. 차기 신경 경로 설계 (`G-MIXDOG-03`, 0-Gradient 동결 준비 상태)

`core/neural_esls_g3.py`와 동결 실행기 `experiments/run_g_mixdog_03.py`는 비경사 검증된 `NOUS-ESLS` 원리를 신경 JEPA 표현 학습으로 확장하되, `G-MIXDOG-02`에서 드러난 4가지 결함을 구조적으로 제거한다:
1. **무손실 전랭크 신경 코드 (`code_dim=20 >= obs_dim=16`)**: `dual_code` 14D 압축을 폐기하고, 전랭크 `20D` 코드 + 관측 복원 정규화(`obs_reconstruct`)를 유지하며 `ContinuousSpectralMetricLearner`가 인간 블록 인덱스 없이 비지도 혁신 스펙트럼 $\lambda_j$로부터 연속 사전 $\Omega(\alpha, \beta)$를 직접 구축한다. 판독기 교란을 배제하기 위해 모든 신경 비교군을 스펙트럼·등방 양쪽 판독기로 평가하고 `0`-step `UNTRAINED_RANDOM_ESLS` 대조군을 포함한다.
2. **하류 연결 라이브 예측 틸트 및 오프라인 탐구 불일치 신호**: 틸트 헤드(`_LivePredictiveTiltG3`)는 `base_prediction.detach()` 위에서 Era-3 잔차 예측 오차를 보정하며, `opt_tilt` 소유권 격리(공유 인코더 기울기 `0.0`)를 유지한 채 `experiments/run_g_mixdog_03.py`의 Era-3 평가 예측 출력(`live_pred`)에 직접 연결되고 Era-3 평가 상태에서의 오프라인 탐구 불일치 지표(`offline_inquiry_mean_eig`, 온라인 데이터 수집 아님)를 산출한다.
3. **Era-2/Era-3 데이터 완전 매칭 4개 비교군 및 원자적 재개 (`eval/neural_baselines_g3.py` & `eval/neural_worlds_g3.py`)**: `TunedResidualGRUBaselineG3`(hidden 48)를 포함한 4개 학습 비교군(`NOUS_ESLS_G3`, `NOUS_ESLS_G3_NO_TILT`, `PASSIVE_JEPA_FULLRANK`, `TUNED_RESIDUAL_GRU`) 모두 동일한 Phase-1 Era-2(`1,200` steps) + Phase-2 Era-3(`600` steps) 전이 데이터를 사용하며, 동결 판정기 `evaluate_g3_verdicts`와 루트별 원자 저장(`records/g03_roots/root_{seed}.json`)으로 중단 손실을 차단한다.
4. **강화된 권한 원장 (`core/gradient_ledger.py`)**: `G-MIXDOG-02`의 모든 보안 불변량(배타 락, SHA-256 해시체인, 단조 앵커+1레코드 크래시 복구, `VALID_RUN_KINDS` 강제, 모델당 스텝 상한 변조 탐지, 보호 시드·허용 시드 범위 강제, 승인 상한 명시 필수, 크래시 100% 차감)을 계승하고, `EXTERNAL_PRECOMPUTE` 이벤트와 크래시 예비 포함 CPU 예약 정합성(`0.850 <= 0.90 CPU-h`)을 확보했다. 현재 `G-MIXDOG-03`은 `PENDING_USER_APPROVAL` 및 실제 gradient **`0 steps`**로 엄격히 잠겨 있다.
