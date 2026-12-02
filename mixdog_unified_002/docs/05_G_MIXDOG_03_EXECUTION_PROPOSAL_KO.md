# UFR-002 (05): 차기 신경 학습 경로 **`G-MIXDOG-03`** 동결 실행 제안서 (승인 요청용, 현재 0 Gradient Steps)

- **제안 경로 ID**: `G-MIXDOG-03`
- **현재 상태**: `PENDING_USER_APPROVAL` (실행된 신규 gradient **`0 steps`**, 이전 `G-MIXDOG-01`/`G-MIXDOG-02` 예산 승계 없음)
- **동결 코드 경로**:
  - 모델: `mixdog_unified_002/core/neural_esls_g3.py` (`NeuralESLSG3`)
  - 권한 원장: `mixdog_unified_002/core/gradient_ledger.py` (`GradientAuthorityLedger`)
  - 신경 평가 환경: `mixdog_unified_002/eval/neural_worlds_g3.py` (`generate_neural_g3_world`)
  - 강순차 기준선: `mixdog_unified_002/eval/neural_baselines_g3.py` (`TunedResidualGRUBaselineG3`)
  - 동결 실행기: `mixdog_unified_002/experiments/run_g_mixdog_03.py`
  - 등록부: `mixdog_unified_002/records/GRADIENT_REGISTRATION.json`

---

## 1. 과학적 목적 (왜 `G-MIXDOG-03`이 필요한가)

비경사 단계에서 `NOUS-ESLS`의 핵심 수학 원리(무손실 전랭크 연속 스펙트럼 계량 수송, 접공간 직교 결손 판별, 유계 문법 자율 학습기 합성)는 검증되었다. 그러나 비선형 신경 인코더가 관측 스트림에서 전랭크 코드(`code_dim=20 >= obs_dim=16`)를 학습하면서 동시에 (1) `G-MIXDOG-02`의 `G2-H1` `s1` 붕괴를 해결하고, (2) 인간 블록 인덱스 없이 `ContinuousSpectralMetricLearner`를 적용했을 때 **무작위 비학습 인코더(`UNTRAINED_RANDOM_ESLS`) 대비 실제 신경 인코더 학습 이득**과 소표본 `y2` 우위·`y_bg` 무회귀를 달성하며, (3) **동일 Era-2/Era-3 데이터 조건**에서 분리된 `live_tilt`가 공유 인코더를 교란하지 않고 Era-3 예측 오차를 줄이며 오프라인 탐구 불일치 신호(`offline_inquiry_mean_eig`)를 산출하는지는 실제 신경 경사 학습에서만 검증할 수 있다.

---

## 2. 동결된 4개 비교군 + 비학습 대조군 (루트당 `7,200` steps = 4 arms × `1,800` steps, Era-2/Era-3 데이터 완전 매칭)

모든 4개 학습 비교군은 **Phase 1 Era-2 (`1,200` steps) + Phase 2 Era-3 (`600` steps)**의 동일한 전이 데이터 분포와 총 스텝 예산을 받으며, 모든 신경 인코더는 `ContinuousSpectralMetricLearner`와 `UniformIsotropicMLLearner` **양쪽 판독기**로 동시 평가된다.

| 비교군 ID | 모델 및 설정 | Phase 1 (Era 2) + Phase 2 (Era 3) | 검증 목적 |
| --- | --- | --- | --- |
| `NOUS_ESLS_G3` | `NeuralESLSG3(code_dim=20, use_live_tilt=True)` | `opt_enc` 1,200 (Era 2) + `opt_tilt` 600 (Era 3) = **1,800** | 공유 인코더 동결 상태로 분리 라이브 틸트만 Era-3 적응 + 오프라인 탐구 불일치 평가 |
| `NOUS_ESLS_G3_NO_TILT` | `NeuralESLSG3(code_dim=20, use_live_tilt=False)` | `opt_enc` 1,200 (Era 2) + `opt_enc` 600 (Era 3) = **1,800** | 동일 Era-3 데이터로 공유 인코더를 직접 미세조정한 대조군 (Era-3 적응 vs Era-2 보존 트레이드오프 분리) |
| `PASSIVE_JEPA_FULLRANK` | `NeuralESLSG3(code_dim=20, innov_target=None)` | `opt_enc` 1,200 (Era 2) + `opt_enc` 600 (Era 3) = **1,800** | 혁신 잔차 목적 제거 대조군 (스펙트럼/등방 양쪽 판독기 동시 평가) |
| `TUNED_RESIDUAL_GRU` | `TunedResidualGRUBaselineG3(hidden_dim=48)` | `opt_gru` 1,200 (Era 2) + `opt_gru` 600 (Era 3) = **1,800** | LayerNorm + 잔차 스킵을 갖춘 강력한 순차 신경 기준선 (동일 Era-2/Era-3 매칭) |
| `UNTRAINED_RANDOM_ESLS` *(0-step 대조군)* | `NeuralESLSG3(code_dim=20)` 초기 가중치 | **`0` steps** (경사 미사용) | 스펙트럼 판독기 효과와 실제 신경 인코더 경사 학습 이득의 분리 |

---

## 3. 사전 등록 가설 및 동결 판정 기준 (`G3-H1`–`G3-H6`, `evaluate_g3_verdicts` 동결)

모든 MSE 비교 기준은 상대 오차 `rel_diff(a, b) = (a - b) / b`의 24루트 95% 부트스트랩 신뢰구간 상한(`ci_hi`)을 사용한다. `G3-H1`·`G3-H2`는 **Phase 1(Era-2 1,200스텝 종료 직후, Era-3 학습 이전)** 인코더에서 평가하여 Era-3 미세조정 드리프트 교란을 원천 차단한다.

1. **`G3-H1_lossless_fullrank_neural_source_preservation`**: `NOUS_ESLS_G3` 20D 코드(Phase 1)의 24루트 평균 `min_source_r2 >= 0.90` 및 `s1_r2 >= 0.90`.
2. **`G3-H2_coordinate_free_neural_spectral_transport`**: Phase 1 종료 시점(Era-3 드리프트 `0`)에서 인간 블록 인덱스 `0`으로 `y2`(`n_few=24`)에서 `NOUS_ESLS_G3` 스펙트럼 판독기가 `PASSIVE_JEPA_FULLRANK` 등방(`ci_hi < -0.10`), `TUNED_RESIDUAL_GRU`(`ci_hi < -0.10`), **및 동일 스펙트럼 판독기 적용 `0`-step `UNTRAINED_RANDOM_ESLS`(`ci_hi < -0.05` — 판독기 이득과 분리해 실제 신경 인코더 경사 학습 이득을 검증하는 핵심 항목)**를 모두 앞서고, `y_bg`에서 `PASSIVE_JEPA_FULLRANK` 등방 대비 무회귀(`ci_hi <= +0.03`). 동일 스펙트럼 판독기 적용 `PASSIVE_JEPA_FULLRANK` 비교치(`y2_rel_mse_vs_passive_matched_spectral`)도 함께 보고한다.
3. **`G3-H3_live_tilt_closed_loop_era3_gain`**: 동일 Phase-2 Era-3 데이터 조건에서 분리된 `live_tilt`가 자체 동결 기저(`era3_mse_base_only`) 대비 Era-3 MSE를 유의하게 감소시키고(`ci_hi < -0.10`), Era-3 미세조정 `NOUS_ESLS_G3_NO_TILT` 대비 Era-3 MSE에서 비열위 또는 우위(`ci_hi <= +0.05`)이며, 오프라인 탐구 불일치 신호(`offline_inquiry_mean_eig > 0.01`, 온라인 데이터 수집이 아닌 Era-3 평가 상태 오프라인 지표임을 명시)와 공유 인코더 기울기 유출 `0.0`을 충족. Era-3 이후 보존 차이(`s1_r2_post_era3_diff_vs_notilt_finetuned`, `y2_rel_mse_post_era3_vs_notilt_finetuned`)를 병기한다.
4. **`G3-H4_strong_gru_matched_comparison`**: 동일 Phase-1/Phase-2 Era-2/Era-3 데이터 조건에서 `NOUS_ESLS_G3` vs `TUNED_RESIDUAL_GRU`의 Era-3 예측 MSE 및 Phase-1 `y2` MSE를 방향과 무관하게 정직 보고(`DESCRIPTIVE_REPORTED`).
5. **`G3-H5_strict_3way_ownership_and_ledger_integrity`**: `24/24` 루트에서 `max_tilt_to_enc == 0.0`, `max_y_to_enc == 0.0`, `live_tilt_own_grad_norm > 0.0`을 충족하고, 동결 판정기 `evaluate_g3_verdicts`가 실제 원장 요약(`LedgerSummary`)과 커밋 루트(`committed_roots`)를 읽어 `open_lease_ids == ()`, `aborted_or_crashed_steps == 0`, `aborted_or_crashed_cpu_h == 0.0`, `external_precompute_wall_sec > 0.0`, `record_count > 0`, **통합 CPU(`total_combined_cpu_h = lease + EXTERNAL_PRECOMPUTE <= max_cpu_hours`)**, 그리고 **전 24루트의 원장 `COMMIT` 및 `actual_steps == 7200`**을 직접 검증.
6. **`G3-H6_honest_failure_preservation`**: 동결 판정기 `evaluate_g3_verdicts`가 미지지 항목을 사후 기준 완화 없이 원판정(`NOT_SUPPORTED`)으로 보존.

---

## 4. 시드·예산·안전 계약 (0-Step 사전 검증 완료)

| 항목 | 제안 규격 |
| --- | --- |
| **독립 DEV 루트 시드** | `998001–998024` (24개 루트; 보호 시드·F015-O·UFR-001·UFR-002 비경사 시드와 완전 분리) |
| **비보고 스모크 시드** | `998025` (1개 루트, 4 arms × 600 steps = `2,400` steps) |
| **모델당 스텝 상한** | `2,000` steps (계획 `1,800` steps/arm; 원장 이력 변조 탐지 적용) |
| **총 스텝 상한** | **`182,400` steps** = 스모크 `2,400` + DEV 24루트 `172,800` + 보수적 크래시 예비 1루트 `7,200` |
| **통합 CPU 예산 상한 및 스레드 고정** | `torch.set_num_threads(1)` 고정(멀티스레드 CPU 시간 팽창 차단), 예상 `~0.30 CPU-h`, 요청 상한 **`0.90 CPU-h`** (**리스 내부 학습·평가·저장 CPU + `EXTERNAL_PRECOMPUTE` 사전계산 CPU 합산**에 대해 원장이 모든 기록·예약·커밋 시점에 `0.90 CPU-h` 상한을 공동 강제; 예약 합계 `0.05 + 24×0.032 + 0.032 = 0.850 <= 0.90 CPU-h`, 로컬 CPU 전용, GPU/유료 API `0`) |
| **커밋-전 원자적 체크포인트·루트 저장 및 원장 교차 검증** | 각 루트의 Phase-1 및 Phase-2 모델 가중치·사전 은행·모델 설정(`records/g03_checkpoints/root_{seed}.pt`, 스모크 `smoke_998025.pt`)과 `checkpoint_sha256`이 기록된 루트 JSON(`records/g03_roots/root_{seed}.json`)을 활성 리스 내부에서 `COMMIT` 직전 `fsync`+`os.replace`로 원자 저장(저장 CPU도 리스에 계상). 재개 및 최종 집계 시 JSON 존재만으로 완료를 인정하지 않고 원장 `COMMIT`·`actual_steps == 7200`·`checkpoint_sha256`을 교차 검증하며 미커밋 고아 파일은 거부 |
| **외부 사전계산 계상** | Era-1 사전 은행 적합 및 데이터 준비 CPU를 `EXTERNAL_PRECOMPUTE` 이벤트로 동일 해시체인에 기록하고 리스 CPU와 합산(`total_combined_cpu_h`)해 `0.90 CPU-h` 상한에 공동 적용 |
| **정보 경계 및 소유권** | `context_ids=0`, 평가자 잠재 변수 `0`, 보호 시드 원장 차원 하드 차단 (`PROTECTED_CONFIRMATION_SEEDS`), 3-way 옵티마이저 소유권 강제 |
| **사전 계약 통과 증거** | `run_g_mixdog_03.py --mode dry-run-contract` 통과 (`executed_gradient_steps=0`, `ownership_audit.ok=True`, `notilt_era3_mse=95.74`, `offline_inquiry_mean_eig=0.090 > 0`, `checkpoint_roundtrip.ok=True` [`367,059` bytes Phase-1/Phase-2 재로드 일치 `<1e-6`], `verdict_keys=6`, `lock_blocked=True`) |

---

## 5. 사용자 승인 요청 항목

사용자가 아래 항목을 명시적으로 승인하기 전까지 `G-MIXDOG-03`은 `PENDING_USER_APPROVAL` 및 `0 steps`로 유지된다.
1. 경로 `G-MIXDOG-03`의 DEV 시드 범위 `998001–998024` 및 비보고 스모크 시드 `998025` 승인 여부.
2. 총 스텝 상한 `182,400` steps (모델당 `2,000` steps, 예비분 `7,200` steps는 비정상 중단 정산 전용), CPU 상한 `0.90 CPU-h` 승인 여부.
3. 동결 커밋 기준 스모크 1루트 선행 통과 후 DEV 24루트 실행 및 독립 사후 감사 진행 승인 여부.
