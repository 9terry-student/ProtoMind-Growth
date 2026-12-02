# UFR-002 (00): 총괄 연구 보고서 — **NOUS-ESLS** 비경사 검증·`G-MIXDOG-03` 실행 결과 및 독립 사후 감사

- **연구 식별자**: `NOUS-JEPA-MIXDOG-UNIFIED-002` (UFR-002)
- **브랜치**: `research/nous-jepa-mixdog-unified-002` (기준 커밋 `8854dfaa50e13f375fe0f8aa359d2abbcf1a23d3`, 실행 전 동결 커밋 `f57f31102b62b2f7ba0e0dfab3b68c71925f2e96`, `mixdog_unified_001/` 불변 보존)
- **실행 권한 및 비용 준수**:
  - 비경사 단계: `0 steps`, `~0.0055 CPU-h`.
  - 사용자 승인 `G-MIXDOG-03` DEV 실행 완료 후 영구 잠금(`COMPLETED_DO_NOT_EXECUTE`): 스모크 `998025` (`2,400` steps) + DEV 24루트 `998001–998024` (`172,800` steps) = 총 **`175,200 / 182,400` steps**, 통합 CPU **`0.100599 / 0.90 CPU-h`** (`0` OPEN/ABORT/CRASH), GPU `0.0`, 유료 API/과금 `0원`.
- **기존 자산 보호**: `G-MIXDOG-01`(`CLOSED_DO_NOT_EXECUTE`), `G-MIXDOG-02`(`COMPLETED_DO_NOT_EXECUTE`), `G-MIXDOG-03`(`COMPLETED_DO_NOT_EXECUTE`), UFR-001 ZIP 4종 및 UFR-002 사전동결 ZIP 불변 유지.

---

## 1. 핵심 연구 결론 요약

1. **표현 손실 및 인간 블록 인덱스 제거 (`U2-H1`, `U2-H2`, `U2-H3` — SUPPORTED + D1 확인)**:
   - 전랭크 무손실 표현과 비지도 정준 혁신 스펙트럼 $(v_j, \lambda_j)$ 기반 **연속 스펙트럼 계량 수송(`ContinuousSpectralMetricLearner`)**은 `GL(16)` 가역 선형 변환 불변 오차 `3.05e-13`, 전 원천(`s0–s3`) 최소 선형 복원 $R^2 = 1.0000$을 달성하며 `OPERA-v1` 14D 손실 병목의 `s1` 붕괴($R^2 = 0.494 \to 1.000$, `+0.506`)를 구조적으로 제거했다.
   - 인간 지정 블록 인덱스 **0개**로 신규 법칙 `y2`(`n_few=24`)에서 `Uniform-Isotropic-ML` 대비 **`-53.0%`**(`24/24` 승), `RandomKnowledge-ESLS` 대비 **`-55.6%`**(`24/24` 승)을 기록했고, 배경 법칙 `y_bg`에서 회귀가 없었다(`-6.3%`, CI `[-13.0%, +0.5%]`).
   - *(감사 보완 D1)* 인간 지정 2-블록 `OPERA-v1 Exact-ML`과 직접 비교하면 평균 `+2.78%` / 중앙값 `+0.02%`로 **우위가 아닌 대등(parity)**이며, 핵심 진전은 **인간 블록 인덱스를 제거하고 `s1` 무손실을 동시에 달성**한 점이다.
   - 단순 직교 회전 $Q \in O(16)$만으로 등방 학습기의 예측이 `2.89e-14` 이내 항등 불변임을 확인해 반례 `U2-C1`을 실증했다.

2. **최적화 실패 vs 구조 신기성의 엄밀 분리 (`U2-H4`, `U2-H5` — SUPPORTED)**:
   - 접공간 직교 분해 + `cal` 추정 **Stein Principal Hessian($H_{\text{PHD}}$) + SAVE** 비선형 증인 부분공간 + 유한표본 기함수-단조 $\tanh$ 다중 스케일 베팅 e-과정을 구현했다.
   - 미최적화 선형 법칙(`W_under = 0.45 W*`)에서 거짓 세포 생성률 **`0.0%` (`0/24`)**, `REFINE_EXISTING` **`100%` (`24/24`)**(단순 잔차 임계값 기준선 거짓 생성률 `100%`), 참된 비선형 구조 신기성에서 `SYNTHESIZE_NEW` **`95.8%` (`23/24`)**를 달성했다.

3. **유계 대수 문법 내 자율 개념세포 합성·재귀 연쇄·다중 시대 다양성 (`U2-H6`–`U2-H9` — SUPPORTED + D2 한계 명시)**:
   - 이전 3개 시대에서 관측 잔차만으로 발견한 개념세포를 합성해 Era 4에서 `Fixed-Menu`(`-80.2%`), `Raw-Quadratic-Ridge`(`-70.6%`), `RBF-Kernel-Ridge`(`-75.9%`), `RandomConcept-ESLS`(`-79.1%`)를 모두 큰 폭으로 앞섰다.
   - 귀무 Era 4 거짓 합성률은 **`0.0%` (`0/24`)**(비보정 전쌍 선택기 `58.3%`), Era 4 합성 세포를 Era 5에 재사용하는 **깊이-2 재귀 연쇄(`U2-H8`)**는 비연쇄 라이브러리 대비 **`-53.0%`** MSE 감소를 보였다.
   - 표본량·용량 매칭 통제(`U2-H9`)에서 구조적 다양성 환경의 다중 시대 이득은 **`-75.6%`**인 반면, 비다양성 대조 환경(반례 `U2-C5`)에서는 **`+0.5%`**(CI `[-0.26%, +1.24%]`)로 정확히 소멸했다.
   - *(감사 보완 D2 — Level 3 경계)* 본 합성 이득은 **원시 대수 문법 `{*, tanh·}` 내부(또는 근사 가능) 법칙에 한정**된다. 문법 외 법칙인 `sin(2 c1)·c2`에서는 승격률 `8.3%`(RBF 대비 `-4.1%`), `|c1|·c2`에서는 승격률 `16.7%`(RBF 대비 **`+57.1%` 열위**)로 명확한 경계를 확인했다.

4. **정직하게 보존·강등된 실패 및 교란 발견 (`U2-H10`, `U2-H11`, `U2-H12` — D3/D4/D5 감사 반영)**:
   - **`U2-H11` (`NOT_SUPPORTED` 원판정 보존)**: 관측 반사실 기반 DAG 인과 귀속(`diagnose_and_revise_dag`, 오라클 `parent_targets` 제거)은 원래 실험에서 능동(`95.8%`/`100%`)뿐 아니라 수동(`100%`/`100%`)에서도 고성능을 내어 능동 우위를 입증하지 못했다. 나아가 사후 진단 D4의 미세 혼합 오염(`0.8*true + 0.6*drift`, 실제 수동 부모 상관 `0.775`)에서는 능동 격리율 **`54.2%`**가 수동 **`91.7%`**보다 **열위**였다(극단 프로브 분산 팽창 여부는 미검증 가설).
   - **`U2-H10` (사전등록 기준 통과, D3 교란 확인으로 해석 강등)**: 수동 상관 가우시안 정책 대비 `-78.5%` 이득이 나타났으나, 동일 행동 메뉴 무작위 추출 대조군(`Random-Same-Menu`) 추가 검증(D3)에서 능동 EIG vs 동일 메뉴 무작위는 평균 **`-1.15%`**(중앙값 `-0.47%`, `12/24` 승)로 **이득의 거의 전부가 EIG가 아닌 행동 메뉴 범위(coverage) 효과**임을 확인했다.
   - **`U2-H12` (사전등록 기준 통과, D5 구조적 한계 확인으로 해석 강등)**: 볼록 가중 평균 FFL은 단일 동질 세포 대비 `-20.2%` 및 대형 오염 `100%` 격리를 보였으나, 동일 3개 세포의 **공동 가법 릿지(Joint-Additive Ridge)** 대비 **`+557.4%` 열위**였고, 미세 오염(D5)에서는 MSE 비 CI 상한 `1.052`(최대 `1.076`)로 `<= 1.05` 기준을 초과했다. 볼록 평균 FFL은 *상호 배타적 전체 법칙 후보* 결합에는 적합하나 *상보적 가법 하위 법칙* 결합에는 수축 편향을 일으킨다.

5. **승인된 `G-MIXDOG-03` 신경 학습 DEV 24루트 실행 완료·영구 잠금 및 독립 사후 감사 `PASS` (`3/5` 가설 SUPPORTED + `1` 기술 보고, `G3-H2`·`G3-H3` NOT_SUPPORTED 원판정 보존)**:
   - 동결 커밋 `f57f311` 기준 스모크(`998025`, `2,400` steps)와 DEV 24루트(`998001–998024`, `172,800` steps)를 `175,200 / 182,400` steps·통합 CPU `0.100599 / 0.90 CPU-h`(`0` OPEN/ABORT/CRASH)로 완주하고 `COMPLETED_DO_NOT_EXECUTE`로 영구 잠금했다.
   - 독립 사후 감사(`review-ufr002-g03-postaudit`)는 **실행·무결성 `PASS`**(`25/25` 체크포인트 재평가 불일치 `0`, 추가 스텝 `0`)를 확정했다.
   - **통과 항목**: `G3-H1`(`SUPPORTED`, `min_source_r2 = 0.9611`, `s1_r2 = 0.9615` — 단, 16D 원시 관측 `1.000` 대비 `~3.9%` 손실), `G3-H5`(`SUPPORTED`, `24/24` 3-way 소유권·원장·체크포인트 무결성), `G3-H6`(`SUPPORTED`, 실패 원판정 보존), `G3-H4`(`DESCRIPTIVE_REPORTED`).
   - **정직하게 보존된 실패 및 규명된 원인**:
     - **`G3-H2` (`NOT_SUPPORTED`)**: `y2` 3개 기준(`vs PASSIVE_UNIF -55.0%`, `vs GRU -50.1%`, `vs UNTRAINED_SPEC -69.6%`, `24/24` 승; 동일 스펙트럼 `vs PASSIVE_SPEC -15.1%`)은 모두 통과했으나 **`y_bg` 무회귀 기준(`<= +3.0%`)을 `+15.3%`(CI `[+0.5%, +30.5%]`)로 미달**했다. 원인은 20D 코드의 실효 랭크가 16이어서 하위 4개 영공간 방향(분산 `0.03%`)이 비정규화 백색화에 의해 증폭된 것이며(상위 16D 절단 시 `y_bg MSE 0.827 → 0.583`로 `PASSIVE_UNIF 0.752` 추월), 현재 환경에서 원시 관측 직접 입력이 학습 인코더를 앞선다는 한계도 규명되었다.
     - **`G3-H3` (`NOT_SUPPORTED`)**: 분리 `live_tilt`는 자체 기저 대비 `-12.3%`(CI 상한 `-8.1%`, `< -10%` 미달), 미세조정 `NO_TILT` 대비 **`+71.9%` 열위(`0/24` 승)**, `GRU` 대비 `+98.6%` 열위였다. 원인은 (a) Phase-1 기저 예측기의 Era-2 과적합(`train 0.58` vs `test 4.06`) 동결, (b) `live_tilt`의 상태 표현 `z_t` 미입력 병목(`(base_pred, action)` 최적 선형 보정도 `5.28 > NO_TILT 4.48`), (c) Era-3 과적합(`train 1.68` vs `test 7.72`), (d) 인코더 동결의 보존 이득 부재(`NO_TILT`가 오히려 `s1_r2_post_era3`를 `+0.010` 개선)로 규명되었다.

---

## 2. 문서 및 핵심 아티팩트 색인

- `docs/01_G02_DIAGNOSIS_AND_COMPETING_PARADIGMS_KO.md`: G-MIXDOG-02 진단, 경쟁 패러다임 비교, 출처(Provenance) 분류
- `docs/02_UNIFIED_MATH_COUNTEREXAMPLES_AND_PROOFS_KO.md`: 반례 `U2-C1`–`U2-C5`, 정리 `U2-M1`–`U2-M5` 및 유한표본 $\tanh$ e-과정 증명
- `docs/03_NOUS_ESLS_ARCHITECTURE_KO.md`: NOUS-ESLS 아키텍처 및 G-MIXDOG-03 설계 명세
- `docs/04_NONGRAD_VERIFICATION_AND_AUDIT_KO.md`: 12개 가설 정량 결과, 독립 감사 및 D1–D5 보완 진단 보고
- `docs/05_G_MIXDOG_03_EXECUTION_PROPOSAL_KO.md`: 실행 전 동결된 `G-MIXDOG-03` 신경 학습 실행 제안서
- `docs/06_G_MIXDOG_03_RESULTS_AND_POSTAUDIT_KO.md`: `G-MIXDOG-03` DEV 24루트 최종 결과, 실패 원인 진단 및 독립 사후 감사 보고서
- `records/UFR002_NONGRAD_RESULTS.json`, `records/UFR002_ADVERSARIAL_DIAGNOSTICS.json`, `records/G_MIXDOG_03_RESULTS.json`, `records/G_MIXDOG_03_SMOKE_RESULT.json`, `records/G_MIXDOG_03_AUTHORITY_LEDGER.jsonl`: 원시 실험·진단·권한 원장
- `records/g03_roots/` (`24`개 루트 JSON) & `records/g03_checkpoints/` (`25`개 Phase-1/Phase-2 `.pt` 체크포인트)
- `records/INDEPENDENT_AUDIT_UFR002.md`: 전 라운드 독립 적대적 감사 기록 (사전 4라운드 + 사후 감사 `PASS`)
