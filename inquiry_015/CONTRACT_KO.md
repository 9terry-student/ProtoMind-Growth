# H-B-INQUIRY-015 개발 계약

2026-11-25 KST · Complexity-Aware Competing Explanations & Compositional Extrapolation

## 1. 가설과 연구 목적

**Core가 경쟁 설명의 실제 표현 복잡도와 순차 예측 증거를 중복 계산 없이 함께 평가하면, 적은 경험으로 유효한 설명을 선택하고 미경험 개념 조합으로 일반화하면서도 비가법 관계와 희귀·부분 유효 구조를 보존할 수 있는가?**

사전 감사의 6대 명시 항목은 [PRIOR_AUDIT_014_KO.md](PRIOR_AUDIT_014_KO.md)에 기록했다.

## 2. 복잡도 평가 설계 (중복 계산 금지 및 진정 베이지안 vs 근사 전문가 가중 구분)

순차 사전예측(prequential) 베이즈 예측 확률 $\sum_t \log p_m(y_t \mid x_t, D_{<t})$는 모수 불확실성을 통합한 주변 우도와 일치하므로, 여기에 모수 수에 비례하는 BIC/AIC 패널티를 별도로 덧붙이면 모수 복잡도를 중복 계산하게 된다. 본 연구는 중복 계산을 피하면서 다음 세 방식을 공정 비교한다.

1. **`COMPETING_014` (기존 근사 전문가 가중)**: 014의 고정 사전 패널티(`NULL 0`, `ARCHIVE/REMAP -0.5`, `RAW_REFIT/COMP_TABLE/COMP_FACTOR -1.5`, `SCOPE_RESCUE -3.0`) + 점추정 MAP 로지스틱(`COMP_FACTOR`) + 탐욕 단일 마스크 선택.
2. **`COMPLEXITY_FIXED` (사전 정의 구조 기술 길이 기반 가중)**: `COMP_FACTOR`에 Laplace-probit 예측 불확실성($\sigma(\mu/\sqrt{1+\frac{\pi}{8} x^\top H^{-1} x})$)을 적용하고, 각 설명 가족의 **정적 조합 탐색 공간 크기**와 구조 계층 기술 길이만으로 사전 확률을 부여한다(`NULL`: $0$; `ARCHIVE`/`REMAP`: $-\log 2$; `COMP_FACTOR`: $-\log 7 - \log 2$ [가법]; `COMP_TABLE`: $-\log 7 - \log 2 - \log 2$ [비가법 상호작용 표]; `RAW_REFIT`: $-\log 22$; `SCOPE_RESCUE`: $-\log(6|H|(|H|-1))$).
3. **`COMPLEXITY_ADAPTIVE` (경험 기반 유효 복잡도 및 가족 내 베이즈 주변화)**:
   - `COMP_FACTOR`, `COMP_TABLE`, `RAW_REFIT` 내부의 후보 마스크(센서 선택)를 탐욕 단일 선택이 아니라 **가족 내 정확한 베이즈 예측 모델 평균(within-family Bayesian predictive averaging)**으로 적분한다(기본 구조 사전 $1/2$, 추가 센서 각 $1/12$; `RAW_REFIT` 차수별 균등 사전). 이로써 `NULL`, `ARCHIVE`, `REMAP`, `RAW_REFIT`, `COMP_TABLE`, `COMP_FACTOR`는 **진정한 순차 베이즈 주변 우도(true Bayesian prequential marginal likelihood)**에 기반한 사후분포를 형성하며, 모수 복잡도 이중 차감 없이 관측으로 식별 가능한 유효 자유도($d_{\text{eff}} = \mathrm{tr}((H+\Lambda)^{-1}H)$ 및 식별 셀 수 $k_{\text{ident}}$)가 사전예측 우도에 자연스럽게 반영된다.
   - `SCOPE_RESCUE`는 014의 1비트 분할 구조를 유지하되 온라인 최적 분할 플러그인에 정확한 조합 탐색 공간 사전 $-\log(6|H|(|H|-1))$을 결합한 **근사 전문가 가중**으로 구분 기술한다.
   - 014 수치에 맞춘 임의 패널티 보정이나 `COMP_FACTOR` 우대 가산점은 두지 않는다(가족 계층 사전은 `NULL` $0$, 단일 재사용 `ARCHIVE`/`REMAP` $-\log 2$, 신규 표현 `COMP_FACTOR`/`COMP_TABLE`/`RAW_REFIT` 동일하게 $-\log 4$, 범위 분할 `SCOPE_RESCUE` $-\log(6|H|(|H|-1))$).

## 3. 독립 개발 세계 24개 (8개 반증 환경 × 3개 독립 세계)

독립 단위는 세계다. 기존 `di14-*`는 진단·회귀에만 쓰며, 신규 `di15-*` 24개 세계를 사전 고정한다.

1. `additive_comp` (`di15-a01..a03`): 두 대상(`a=2, 3`) 모두 1단계 개념 `(f1, g1)` + 추가 비트 `b2`의 가법 로짓 조합이며, 특정 참 개념 출력 3-튜플 `(f*, g*, b2*)` 문맥을 전량 `world.sealed`에 격리한다.
2. `nonadditive_comp` (`di15-x01..x03`): 두 대상 모두 `(f1, g1, b2)`의 비가법 상호작용(XOR/패리티 기반 비선형 표).
3. `mixed_comp` (`di15-m01..m03`): `a=2`는 미경험 조합 격리 가법 관계, `a=3`은 비가법 상호작용.
4. `partial_scope` (`di15-p01..p03`): 숨은 예외 비트 `axes[5]`에 따라 영역 절반은 `ARCHIVE`, 절반은 `REMAP`이 성립.
5. `missing_source` (`di15-u01..u03`): 원천 `a=1`이 0·1단계 모두 순수 `Bernoulli(0.5)` 잡음(원천 개념 미형성 + 잡음 원천 거짓 개념 등록 검증). 대상은 `(f1, bit(axes[2]), bit(axes[4]))`에 의존.
6. `source_shift` (`di15-s01..s03`): `a=2` 원천 추종(`REMAP`), `a=3` 과거 유지(`ARCHIVE`).
7. `independent_raw` (`di15-r01..r03`): 원천 `a=0, 1`은 정상 개념 형성되나 대상 `a=2, 3`은 원천 개념과 완전히 독립인 원시 센서 `(axes[4], axes[5])` 법칙을 따름.
8. `true_iid_null` (`di15-n01..n03`): 0단계는 학습 가능, 1단계 두 대상 모두 순수 `Bernoulli(0.5)` IID Null.

## 4. 실험 A (동일 경험 10정책) 및 실험 B (능동 탐구 4정책)

- **실험 A (`REPLAY`, 대상당 32회 동일 관측)**: `COMPETING_014`, `COMPLEXITY_FIXED`, `COMPLEXITY_ADAPTIVE`, `NO_FACTOR`, `NO_TABLE`, `NO_REUSE`, `STRONG_RAW`(22특징 pairwise Laplace-probit 로지스틱 + 0..3비트 원시 베이즈 표 앙상블 + `NULL`), `GATE_013_BEST`, `UNIFORM_0.5`(고정 0.5), `NULL_ONLY`(적응형 Beta(2,2)).
- **실험 B (`ONLINE`, 표현 학습기 `COMPLEXITY_ADAPTIVE` 고정, 대상당 32회)**: `ONLINE_RANDOM`, `ONLINE_JSD`(순수 JSD 상위 8), `ONLINE_GENERAL_ACTIVE`(강한 일반 능동 탐색: 예측 엔트로피/분산 + 미탐색 원시 문맥 커버리지), `ONLINE_JSD_COVERAGE`(JSD 상위 6 + 대표 커버리지 2). 전체 봉인 예측과 미경험 조합 외삽 성능을 독립 측정한다.

## 5. 미경험 조합 4분류·실패 기록 보존·사전 판정 기준

- 미경험 검증 4분류: (1) 새 원시 문맥(`world.sealed`), (2) 환경 참 개념 출력 기준 미경험 조합(`true_extrap_contexts`), (3) Core 실제 획득 개념 출력 기준 미경험 조합(`core_extrap_contexts`), (4) 기존 개념의 신규 대상 법칙 재사용. 개념 획득 성공 조건부 성능과 전체 24세계 무조건부 성능을 병기한다.
- 실패 관계 보존: `ARCHIVE`/`REMAP`에 반례 발생 시 원래 관계·적용 범위, 실패 조건, 실패 당시 예측, 경쟁 설명, 잔존 하위 개념, 후속 설명 재사용 내역을 원시 저널 `failure_records`에 보존한다(저장 자체를 성공으로 가산하지 않는다).
- **사전 통과 기준 (실험 A 무조건부 평가, 사후 변경 금지)**:
  - **K1 (구조적 21세계 전체 우월성)**: `COMPLEXITY_ADAPTIVE`가 `COMPETING_014`, `STRONG_RAW`, `NO_REUSE`, `GATE_013_BEST` 모두보다 Brier·로그 손실이 낮고, `STRONG_RAW`·`NO_REUSE`·`GATE_013_BEST` 대비 로그 손실을 각 `0.02` 이상 개선.
  - **K2 (미경험 개념 조합 외삽)**: `additive_comp` + `mixed_comp` `a=2`에서 `COMPLEXITY_ADAPTIVE`가 `true_extrap_contexts` 로그 손실에서 `COMPETING_014`·`GATE_013_BEST`를 앞서고 `NO_FACTOR`·`STRONG_RAW`를 각 `0.03` 이상 개선하며, `core_extrap_contexts`에서도 `NO_FACTOR`·`STRONG_RAW`를 앞섬.
  - **K3 (비가법·부분유효·독립 구조 보존)**: `nonadditive_comp`에서 `NO_TABLE` 대비 `>= 0.05` 개선 및 `COMPETING_014` 대비 악화 `<= 0.015`; `partial_scope`에서 `GATE_013_BEST`·`STRONG_RAW` 우세; `independent_raw`에서 `GATE_013_BEST` 우세.
  - **K4 (잡음 안전성 및 거짓 등록 억제)**: `true_iid_null`에서 `UNIFORM_0.5`·`NULL_ONLY` 대비 초과 로그 손실 각 `<= +0.025`, `GATE_013_BEST` 대비 `>= 0.20` 개선, 비-NULL 지배 `<= 1/6`; `missing_source`의 잡음 원천 `a=1` 거짓 개념 등록 `0`건.
  - 하나라도 미충족이거나 상충하면 **`DEVELOPMENT_INCONCLUSIVE`**를 유지한다. 공식 확인 시드 추출·실행 `0`회.
