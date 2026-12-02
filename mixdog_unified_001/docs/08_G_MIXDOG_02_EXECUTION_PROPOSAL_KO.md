# G-MIXDOG-02 신규 Gradient 실행 승인 제안서

- **연구 과제**: PROJECT PROTOMIND — NOUS-JEPA — MIXDOG UNIFIED FOUNDATIONAL RESEARCH 001
- **경로 ID**: `G-MIXDOG-02`
- **제안일 (KST)**: 2026-12-02
- **현재 승인 상태**: `PENDING_USER_APPROVAL` (실제 gradient 실행 **0 steps**, 본 제안서 승인 전까지 하드 잠금 유지)
- **관련 문서**:
  - 수학·아키텍처 설계서: `mixdog_unified_001/docs/07_G_MIXDOG_02_MATH_AND_ARCHITECTURE_KO.md`
  - G-MIXDOG-01 종결 및 감사 보고서: `mixdog_unified_001/docs/06_NEURAL_G_MIXDOG_01_RESULTS_AND_AUDIT_KO.md`, `mixdog_unified_001/records/INDEPENDENT_NEURAL_AUDIT_G_MIXDOG_01.md`
  - 실행 등록부 / 시드 등록부: `mixdog_unified_001/records/GRADIENT_REGISTRATION.json`, `mixdog_unified_001/records/SEED_REGISTRY.json`

---

## 1. 최종 수학적 가설 및 사전등록 과학적 판정 기준

모든 판정 기준은 `mixdog_unified_001/experiments/run_g_mixdog_02.py`의 `evaluate_g_mixdog_02_verdicts()`에 사전 동결되어 있으며, 본실행 결과 관측 후 어떠한 임계값 완화나 사후 시드 교체도 허용하지 않는다.

| 가설 ID | 검증 대상 | 사전등록 `SUPPORTED` 판정 기준 (24개 독립 DEV 루트, 95% paired t-CI) |
|---|---|---|
| **G2-H1** | 원천별 비억압 공존 (Per-Source Coexistence) | `OPERA-G2-Full` 14D 코드의 `s1_action` R² 95% CI 하한 > `0.70`, `Full - Passive` 95% CI 하한 > `0.0`, **AND** 모든 비행동 원천(`s0_passive_osc`, `s2_passive_ctx`, `s3_new_law`) **각각 개별** `Full - Passive` 95% CI 하한 ≥ `-0.03` |
| **G2-H2** | 요인 분해 지식-내용 인과성 (Factored Knowledge Causality) | `OPERA-G2-Full` (`Exact-ML Slab+Innov`)의 `y2_novel` (`n_few=24`) paired `log(MSE_Full / MSE_ctrl)` 95% CI 상한 < `0.0`을 **4개 대조군 전부**(`RandomOp-Matched` Exact-ML Slab+Innov, `Passive-JEPA-G2` Exact-ML Slab+Innov, 표준화 `MatchedStrongGRU code_14d` **Exact-ML Isotropic**, 표준화 `MatchedStrongGRU hidden_44d` **Exact-ML Isotropic**)에 대해 동시 충족 **AND** `y_bg_control` 안전성 검증(`log(MSE_ML / MSE_Ridge14)` 95% CI 상한 ≤ `+0.05`) 충족. (부차 요인 분해 `Exact-ML Isotropic 14D`, `Fixed-Ridge 14D`, `Fixed-Ridge 4D` 전량 투명 보고) |
| **G2-H3** | 활성 틸트 포함 3방향 Gradient 소유권 | 24루트 × 3개 JEPA 암 = 72개 모델 전부에서 `active_tilt_count >= 1`, `max_y_to_shared_grad == 0.0`, `max_tilt_to_shared_grad == 0.0`, `max_tilt_to_y_grad == 0.0`, 틸트·y 학습 중 공유 인코더 가중치 변화량 `0.0` |
| **G2-H4** | 홀드아웃 극단+미세 오염 방어 및 독립 게이트 | 보정(`va_cal`)과 평가(`va_eval`)가 완전 분리된 홀드아웃 이전시대 검증에서(`eps_tol=0.15`, `peer_eps_tol=0.25`, `alpha=0.01`) `poison_explosive` 및 `poison_flip` 격리율 `100%`, 독립 게이트 `RandomOp` 격리율 `100%`, 건전 이전시대 연산자 4/4 생존율 `100%`, `defended_mse / clean_mse` 95% CI 상한 ≤ `1.05`, 미세 오염(`0.5x RMS`) 평균 BMA 가중치 ≤ `0.15` |
| **G2-H5** | 실측 신경 학습 드리프트 대비 예측 서명 안정성 | `OPERA-G2-Full`의 연속 AdamW 학습 중 `step 600 → step 1200` 사이 Era 5 테스트 출력에서 `raw_latent_rel_drift - predictive_signature_rel_drift` 95% CI 하한 > `0.0` |
| **G2-H6** | 표본수 정합 미지 Era 6 다중시대 은행 전이 | 미지 Era 6에서 `log(MSE_4era / MSE_1era_matched)` (4개 시대×480=1,920 vs Era 1 4분할×480=1,920 동표본·동앙상블 크기) 95% CI 상한 < `0.0` |

---

## 2. 실제 학습 아키텍처 및 경쟁 대조군 (0-Gradient 실측 확인)

| 비교군 (Arm) | 모듈 / 클래스 | 총 파라미터 수 | 관측 경계 | 특이 사항 |
|---|---|---|---|---|
| **OPERA-G2-Full** | `core/neural_opera_g2.py` (`NeuralOperaG2` + `EnergyMatchedOperatorBank`) | **8,951** (공유 인코더 7,664) | `(O_t, A_t)` 단독 (`context_ids` 0) | Era 1–4 홀드아웃 검증으로만 백색화($\kappa \le 10$) 및 게이트 보정; 단위 혁신 에너지 `1.000000` |
| **OPERA-G2-RandomOp-Matched** | 동일 `NeuralOperaG2` + 직교 회전 에너지 정합 랜덤 은행 | **8,951** | `(O_t, A_t)` 단독 | 출력 RMS 상대오차 `1.78e-16` (`0.625390` vs `0.625390`, `smoke_seed=996037`), 단위 혁신 에너지 `1.000000` (독립 게이트 시 4/4 격리 확인) |
| **Passive-JEPA-G2** | 동일 `NeuralOperaG2` (연산자 차감 0) | **8,951** | `(O_t, A_t)` 단독 | 동일 Era 1–4 검증 타깃 백색화($\kappa \le 10$) + 단위 에너지 `1.000000` |
| **MatchedStrongGRU** | `eval/neural_worlds_g2.py` (`MatchedStrongGRU`, `hidden=44`, `code=14`) | **8,970** (+0.2%) | `(seq_obs, seq_action)` 4-step 순차 관측 | `h -> code_proj -> pred_head` 직결 병목 (0-grad autograd 검증: `code_proj` 기울기 norm `0.03867 > 0`, `smoke_seed=996037`); 표준화 후 대칭 `Exact-ML Isotropic`으로 14D 코드와 44D 은닉 상태 모두 평가 |

---

## 3. 독립 DEV 시드 및 충돌 검증

- **제안 보고용 DEV 시드 범위**: `996013–996036` (**24개 독립 루트**)
- **비보고 전용 스모크/계약 검증 시드**: `996037` (스모크 실행 시 보고용 24개 시드를 절대 선행 노출하지 않고 비용·소유권·잠금 복원만 검증)
- **충돌 검증 결과 (`run_p0_boundary_check.py`)**:
  - 보호 확증 시드(5개): **0건 충돌** (허용 안 됨)
  - 선행 `F015-O` 예약 시드(`988901–988930`, `990001–991999`): **0건 충돌**
  - 비경사 DEV 시드(`995001–995999`): **0건 충돌**
  - 종결된 `G-MIXDOG-01` 시드(`996001–996012`): **0건 충돌** (재사용 금지)
  - 코드 전체 AST 리터럴 스캔(**23개** `.py` 파일): **0건 위반**

---

## 4. 모델별 학습 스텝, 전체 스텝 상한 및 계산 예산 (신규 산정)

기존 `G-MIXDOG-01`의 `96,000` 상한을 복사하지 않고, 24개 루트와 스모크·크래시 예비분을 처음부터 정확히 산정했다.

| 항목 | 산출식 | 스텝 수 | 예상 CPU-h |
|---|---|---:|---:|
| 1. 사전 승인 스모크/비용 probe (1루트, 4암) | `3 JEPA × (350+50+200) + 1 GRU × (400+200)` | 2,400 | ~0.004 |
| 2. 본실행 24 DEV 루트 × 4암 (모델당 `1,800 ≤ 2,000`) | `24 × [3 JEPA × (1,200 rep + 200 tilt + 400 y) + 1 GRU × (1,400 rep + 400 y)]` | 172,800 | ~0.240 |
| 3. 보수적 크래시/재개 예비분 (1루트분) | `1 × 4 × 1,800` | 7,200 | ~0.010 |
| **제안 총 상한 (Hard Cap)** | **1 + 2 + 3 합계 (JEPA + 틸트 + y-헤드 + GRU + 스모크 전량 포함)** | **182,400** | **0.80 CPU-h** (추정 ~0.25 CPU-h, 여유 약 3.2×) |

- **유료 API / 외부 클라우드 과금**: **0원** (로컬 CPU 전용, `torch.set_num_threads(1)`).
- **공식 확증(Protected Confirmation) / 공식 모델 승격**: **불허** (DEV 범위 한정).

---

## 5. Gradient 소유권 및 실행 권한 거버넌스

1. **3방향 소유권 분리 + 런타임 강제 가드**:
   - `OWNER_GROUNDED`: `encoder + base_* + res_*` (`opt_enc` 전용, `y` 및 `context_ids` 0)
   - `tilt:op_tilt_0`: `_PredictiveTiltHeadG2` (`opt_tilt` 전용, `base_prediction.detach()` 입력 → 공유 인코더 기울기 `0.0`)
   - `OWNER_Y`: `y_readout` (`opt_y` 전용, `code.detach()` 입력 → 공유 인코더 기울기 `0.0`)
   - `NeuralOperaG2.train_step()`은 매 호출마다 `optimizer.param_groups`의 모든 파라미터가 `loss_key` 소유 집합에 속하는지 런타임 검사하며, 위반 시 `optimizer.step()` 실행 전에 `GradientAuthorizationError`로 차단한다.
2. **단일 선예약 권한 원장 (`core/gradient_ledger.py`)**:
   - OS 배타 락(`O_CREAT | O_EXCL` + stale lock 감지) + SHA-256 해시체인 JSONL(`records/G_MIXDOG_02_AUTHORITY_LEDGER.jsonl`) + 별도 단조 팁 앵커 사이드카(`.anchor.json`).
   - 모든 실행(`SMOKE`, `PROBE`, `ROOT`)은 잠금 해제 전 `RESERVE`(스텝+CPU 동시 예약)를 `fsync`로 기록하고, 매 스텝(`consume_step`)에서 스텝·모델당 상한·중간 CPU 상한을 검사하며, `COMMIT` 시에도 실측 CPU 상한을 재검증한다.
   - 종료 기록(`COMMIT`/`ABORT`/`CRASHED_CHARGED_FULL`)은 대상 리스가 유효한 `OPEN` 상태임을 사전 검증한 후에만 디스크에 기록하므로 잘못된 호출이 원장을 손상시키지 않는다.
   - 프로세스 강제 종료(`SIGKILL`)나 예외 중단 시 미종결/비검증 리스는 **예약 스텝 100% 및 `max(actual_cpu, reserved_cpu)`를 영구 보수 차감**한다(0 환불).
   - 원장 변조, 절단, 삭제(앵커 불일치), JSON 손상, 사후 상한 불일치, 동일 `ROOT` 시드 중복 실행, 미승인(`PENDING_USER_APPROVAL`)·종결(`CLOSED_DO_NOT_EXECUTE`) 경로는 즉시 fail-closed 차단된다.
   - 모든 사전 점검(`run_p0_boundary_check.py`, `--dry-run-contract`, `unittest`)은 임시 스크래치 원장만 사용하므로 승인 후에도 실제 원장 예산을 1스텝도 소진하지 않는다.
   - `tests/test_g_mixdog_02_contract.py`에서 다중 프로세스 동시 예약 경쟁(TOCTOU), 크래시 재시작, 예외 중단, 원장 변조·절단·삭제(앵커 검증), 사전 검증 보존, 커밋 CPU 상한, 중복 루트 차단, 오배선 옵티마이저 차단 등 전 항목을 **0 gradient steps** 상태로 통과 검증했다.

---

## 6. 실험 중단·재개 및 단일 실행 규칙

- **단일 동결 실행**: 승인 시 `records/GRADIENT_REGISTRATION.json`의 `G-MIXDOG-02` 상태를 `APPROVED`로 갱신한 뒤, 동결 커밋 코드로 (1) `--smoke` 1회 실행으로 실측 CPU·소유권·원장 기록 확인 → (2) 본실행 24루트 1회 완주 순서로 진행한다.
- **중단 및 재개**: 각 루트는 Era 6·오염 진단, 원자적 체크포인트(`root_{seed}.pt.tmp -> .pt`), 원자적 루트 JSON(`root_{seed}.json.tmp -> .json`) 저장까지 모두 `execution_lease` 내부에서 완료한 뒤 `COMMIT`한다. 따라서 저장 중 예외가 발생하면 리스가 보수 `ABORT` 처리되어 재개 시 크래시 예비분으로 동일 루트를 안전하게 재실행할 수 있으며, `COMMIT`된 루트 및 현재 `OPEN` 중인 루트의 중복 실행은 원장이 차단한다. 만약 `SIGKILL`/정전 등 강제 종료로 `OPEN` 리스가 잔존한 경우에는 `GradientAuthorityLedger.reconcile_crashed_lease("G-MIXDOG-02", lease_id)`로 100% 보수 차감(`CRASHED_CHARGED_FULL`, 0 환불) 후 해당 루트를 재개한다. 또한 `--smoke` 실측 CPU의 3배가 루트당 하드 예약 상한(`0.03 CPU-h`) 미만임을 확인한 뒤에만 본실행 24루트에 진입하며, 본실행 종료 시 24개 루트 JSON과 원장의 24개 `COMMIT` 기록 일치를 대조한다.
- **사후 반복 금지**: 본실행 24루트 결과 관측 후 하이퍼파라미터나 판독기 수식을 바꿔 동일 시드(`996013–996036`)를 재실행하지 않는다. 가설이 `NOT_SUPPORTED`로 판정되면 그 실패 판정 자체를 공식 결과로 기록한다.

---

## 7. 독립 사전 감사 결과 및 기준 동결 커밋

- **독립 사전 적대적 감사 (`records/INDEPENDENT_PRE_AUDIT_G_MIXDOG_02.md`, 리뷰어 `review-pre-g02`)**:
  - **1차 감사 (`REJECT`)**: P1 1건(JEPA Exact-ML vs GRU 고정 ridge 비대칭), P2 7건(CPU 상한 미검사, 원장 절단/삭제 복구 취약, 사전검증 전 디스크 기록, 사전점검의 실제 원장 소비, G2-H4 보정·평가 동일 분할, G2-H6 표본수 불균형, RandomOp 방해자 해석 과장), P3 8건 적발 → 전량 근본 수정.
  - **2차 감사 (`CONDITIONAL_APPROVE`)**: 1차 P1/P2 전량 해소 확인, 단 신규 중복 루트 차단으로 인한 P2 회귀 1건(`COMMIT` 이후 체크포인트/JSON 저장 중 크래시 시 재개 불가) 적발 → 비경사 진단·원자적 체크포인트·루트 JSON 저장을 `execution_lease` 내부(`COMMIT` 이전)로 이동하고 회귀 테스트 추가.
  - **3차 최종 감사 (`APPROVE`, Review Gate `PASS`)**: 잔여 **P1 0건, P2 0건** 확정 (비차단 운영 P3 참고 4건은 감사 보고서에 투명 기록).
- **사전 검증 요약 (현재 0-Gradient 상태)**:
  - `run_p0_boundary_check.py`: `PASS` (AST 23개 파일 0 위반, G-01/G-02 스크래치 원장 잠금 차단 확인, 시드 8개 범위 충돌 0)
  - `run_g_mixdog_02.py --dry-run-contract`: `PASS` (`smoke_seed=996037`, `measured_gradient_steps = 0`, `out_rms_rel_diff = 1.78e-16`, 홀드아웃 오염 방어 ratio `1.0044`)
  - 단위 테스트: `31/31 OK` (`test_core_unit.py` 18건 + `test_g_mixdog_02_contract.py` 13건, 실제 원장 미생성 확인)
- **기준 동결 커밋**: 직전 스냅샷 `46ecb36949a5f62911314a07e2b309c9c65bc210` 기반 본 동결 커밋 (`git rev-parse HEAD` 및 최종 보고서·`EXECUTION_STATE.json`에 확정 SHA 기록; 승인 전 실제 gradient `0 steps` 동결).

---

## 8. 사용자 승인 요청 사항

본 제안서와 독립 사전 감사 결과 검토 후, 아래 항목에 대한 명시적 승인을 요청합니다.

1. **`G-MIXDOG-02` DEV gradient 실행 승인**: 시드 `996013–996036` (24루트), 모델당 ≤ `2,000` steps (계획 `1,800`), 전체 상한 `182,400` steps (스모크·GRU·예비분 포함), 총 CPU 상한 `0.80 CPU-h`, 보호 시드 미사용, 유료 과금 0원.
2. *(승인 전까지는 `GRADIENT_REGISTRATION.json`의 `PENDING_USER_APPROVAL` 상태와 실제 gradient `0 steps`를 엄격히 유지합니다.)*
