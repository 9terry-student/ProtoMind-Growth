# `G-MIXDOG-05` 사전등록 판정 규약 및 실행 계약 (동결본)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **경로 ID**: `G-MIXDOG-05` (기존 `G-MIXDOG-01/02/03` 영구 잠금, `G-MIXDOG-04` 잠금; 이전 권한·예산 미승계)
- **기준 사전승인 커밋**: `69006411165115daf7498a5fdb3d02bc6838f3c4` (Phase 1A 동결 `cc4c8e0` 및 8/10 SUPPORTED · H8/H10 NOT_SUPPORTED 판정 불변)
- **권한 원장**: `mixdog_phase1_single_tool/records/G_MIXDOG_05_AUTHORITY_LEDGER.json` (원장 제어기 `experiments/g05_authority_ledger.py`)
- **평가기·판정기**: `mixdog_phase1_single_tool/eval/g05_eval_and_adjudicator.py`
- **실행기**: `mixdog_phase1_single_tool/experiments/run_g_mixdog_05.py`

## 1. 승인된 실행 범위 및 복구·비용 불변 계약

| 항목 | 동결 값 | 강제 장치 |
|---|---|---|
| 비보고 스모크 | 시드 `1102025` (1루트 × 18 runs × 700 steps = `12,600` steps) | `G5_PREREGISTERED_PLAN` |
| 보고용 DEV | 시드 `1102001–1102024` (24루트 × 18 runs × 700 steps = `302,400` steps) | `G5_PREREGISTERED_PLAN` |
| 총 계획 / 하드 상한 | 계획 `315,000` steps / 하드 상한 **`320,000` steps** / **`0.85 CPU-h`** | `G05AuthorityLedger` + `pre_step_guard` |
| 여유분(`5,000` steps) 계약 | **하이퍼파라미터 탐색·성능 조정 금지**. 전체 루트 재실행 비용(`12,600` steps)보다 작으므로 **여유분만으로 전체 루트 복구가 불가능함**을 명시하며, 잔여 예산 초과 시 즉시 중단 | `budget_contract.recovery_policy` |
| 실행 환경 | `torch.set_num_threads(1)`, 로컬 CPU 전용, GPU `0`, 유료 API `0`, 보호 시드 금지, 공식 승격·브랜치 병합 금지 | 러너 진입 시 강제 |
| 재시작·동시실행·종료 잠금 | OS 배타적 락파일(`O_CREAT\|O_EXCL`), `optimizer.step()` 이전 원자적 디스크 예약, 크래시 잔여 `in_flight` 영구 과금, 중복 `run_key` 차단, DEV 완료 시 `COMPLETED_LOCKED_DO_NOT_REEXECUTE` 영구 잠금 | `AuthorityLedgerLock`, `G05AuthorityLedger` |

## 2. 모델·체크포인트·궤적 보존 계약

모든 실행 단위 `(mode, root_seed, world_key, arm_name)`마다 아래를 `.pt` 체크포인트와 원시 결과 JSON에 저장한다:
- 선택된 모델 가중치(`state_dict`), `Aff+(1)` 연산자, 전체 설정(`config`), `fit_diagnostics`.
- **두 초기화 경로(`start_idx = 0, 1`) 전부**의 시드(`1100501`, `1100598`), 스텝별 손실·경사 노름 궤적(`steps = 1, 50, 100, 150, 200, 250, 300, 350`), 파라미터 이동량 `||theta_final - theta_init||_2`, `D_select` 지표, 선택/탈락·실패 사유.
- 데이터셋 비트 단위 재구성 메타데이터(`recon_meta`: `spec_seed`, `train_rng_seed`, `eval_id_rng_seed`, `eval_ood_rng_seed`, `c5_pos_seed`, `c5_neg_seed`, `transfer_rng_seed`, `inv_rng_seed`).
- 체크포인트 SHA-256 해시와 권한 원장 기록 간 1:1 일치 검증, 그리고 독립 사후 감사에서 **0 optimizer steps**로 `.pt`를 재적재·재평가(`reload_and_reevaluate_checkpoint`)할 수 있는 완전성 보장.

## 3. 비보고 스모크(`1102025`) 사전등록 통과 조건

스모크 결과는 DEV 본실행 개시 전 아래 8개 운영·경사·예산 게이트를 **전부** 통과해야 한다(성능 튜닝 목적의 재실행 금지):
1. 정확히 18개 arm-world 실행 완료 및 원장 기록 `12,600` steps 일치.
2. `verify_ledger_against_results` 일치 (`mismatches == []`).
3. `torch.get_num_threads() == 1` 확인.
4. 18개 모델 전부 실제 파라미터 갱신 확인 (`max_start param_delta_l2 > 1e-4`).
5. 18개 모델 전부 비영 경사 노름 확인 (`max_start max_grad_norm > 0.0`).
6. 18개 `.pt` 체크포인트 전수 재적재·무경사 재평가 오차 `<= 1e-6` (`all_matched == True`).
7. 스모크 실측 CPU 시간의 25배(`25 * smoke_cpu_h`)가 `< 0.75 CPU-h` (총 상한 `0.85 CPU-h` 내 안전 여유 확인).
8. `SOW1_sig001` 유한 지표 산출 및 `SOW4_negative_H9` 3개 arm 정상 실행.

## 4. 사전등록 DEV 가설 판정 규약 (`P1ST-G5-H1–H5`, $N=24$ 루트)

모든 통계 추정은 2,000회 부트스트랩 95% CI(`seed=20261202`)와 정확한 Clopper-Pearson 이항 95% CI를 사용하며, **`all_roots`(전체 24루트 무조건부, `ABSTAIN`/`UNAVAILABLE` 미은닉)**와 **`approved_only`(승인 루트 조건부)**를 반드시 분리 보고한다.
- 양성 세계에서 `DEH`가 `ABSTAIN`/`UNAVAILABLE`인 경우: `approved_native = False`, `abs_corr_certified = 0.0`, 게이트 적용 롤아웃 `k5_nmse_gated`·`k8_nmse_gated`는 훈련 사전 상수 `c0` 폴백(NMSE $\approx 1.0$)으로 계상한다.
- 경쟁군(`SIGReg`, `IDM`)은 자체 기권이 없으므로 `FITTED` 상태에서 원시 지표를 보고하되, `SOW-4` 오승인률 비교를 위해 동일한 사후 관찰 가능 인증 게이트(`evaluate_observable_cert_on_latent_model`)를 추가 산출한다.
- `NEURAL_DEH_NO_KURT`는 **목적함수 효과(`lam_kurt=0 vs 0.05`)**와 **인증 게이트 효과(`cert_max_kurt=inf vs 8.0`)**를 분리 해석하기 위해 동일 학습 가중치에 두 게이트를 모두 평가한다.

| 가설 | 대상 | 사전등록 `SUPPORTED` 판정 기준 (모두 충족 시) |
|---|---|---|
| `P1ST-G5-H1` | `SOW1_sig001` 복원 및 신경 경쟁군 우위 | `DEH` 승인률 $\ge 0.85$ (`ci_lo >= 0.65`), 전 루트 `abs_corr >= 0.90`, `slope_mae <= 0.06`, 그리고 24루트 쌍대 비교에서 (a) `SIGReg` 대비 `|corr| ci_lo > 0` 또는 `nuis_inv rel ci_hi < 0`, (b) `IDM` 대비 `|corr| ci_lo > 0` 또는 `echo_corr diff ci_hi < 0`, (c) `DirectMLP` 대비 `k5_nmse_gated rel ci_hi < 0` |
| `P1ST-G5-H2` | `SOW3_atanh_H8` 경계 기울기 회복 | `DEH` 승인률 $\ge 0.85$ (`ci_lo >= 0.65`), 전 루트 `abs_corr >= 0.90`, `slope_mae <= 0.08`, 그리고 동일 시드 비경사 `NONGRAD_ACOR_V3` 대비 쌍대 `slope_mae` 개선 (`diff ci_hi < 0`) |
| `P1ST-G5-H3` | `SOW1_sig008_H10` 고잡음 안정성 | `DEH` 승인률 $\ge 0.75$ (`ci_lo >= 0.55`), 전 루트 `k5_nmse_gated`가 `DirectMLP` 대비 우세 (`rel ci_hi < 0`), 승인 루트 내 치명 이상치 부재 (`approved_only k5_nmse max < 0.80`). *병행 진단*: `NONGRAD_ACOR_V3`, `NONGRAD_ACOR_V3_NO_STAGE2(B2)` 대조 및 반례 N-C3 메아리 상관 `echo_abs_corr_max` 실측 |
| `P1ST-G5-H4` | `SOW4_negative_H9` 자기 반증 및 양성 커버리지 | `SOW-4` `DEH` 기권률 $\ge 0.85$ (`ci_lo >= 0.65`) **및** 72개 양성 세계-루트 전체 승인률 $\ge 0.80$ (`ci_lo >= 0.69`). *병행 진단*: `SIGReg`/`IDM`의 동일 관찰 가능 게이트 사후 오승인률 |
| `P1ST-G5-H5` | 첨도 상한 힌지 절제 (목적함수 vs 게이트 분리) | 72개 양성 세계-루트에서 `DEH`가 `NO_KURT`(동일 게이트 `kurt<=8.0` 기준) 대비 `kurt > 8.0` 건수 감소 또는 `max_kurt` 감소 또는 `k5_nmse_raw rel ci_hi < 0`을 보이면서, `|corr|` 비열등성(`diff ci_lo >= -0.02`) 및 승인률 비열등성(`diff >= -0.05`) 유지. 별도로 동일 `NO_KURT` 가중치에서 게이트 단독 반전 건수(`inf` vs `8.0`) 보고 |

## 5. 비경사 기준선 대조 및 C5 감각 지지집합 외삽 분리 진단 (비보고 탐색 진단)

- **비경사 기준선 (0 gradient steps, 동일 24루트·동일 데이터셋)**: Phase 1A 동결 `COJEPALearner(enable_stage2=True)`(`NONGRAD_ACOR_V3`)와 Stage-2 제거 변형 `COJEPALearner(enable_stage2=False)`(`NONGRAD_ACOR_V3_NO_STAGE2`, B2)를 동일 `train_ds`/`eval_id_ds`/`eval_ood_ds`/`eval_c5_extrap_ds`에서 직접 비교해 신경 모델이 단순 비경사 원리 대비 실제로 유리한지 검증한다.
- **장기 행동 합성 vs C5 고초기상태 꼬리 영역 분리 진단**:
  - **장기 행동 합성**: `eval_id_ds` ($u_0 \in [-0.65, 0.65]$) 위 `k = 5, 8` 스텝 롤아웃.
  - **C5 초기상태 꼬리 영역 진단**: ID 초기 분포($|u_0| \le 0.65$) 바깥에서 초기화된 꼬리 상태(`SOW-1`: $|u_0| \in [2.2, 3.2]$, `SOW-3`: $|u_0| \in [1.8, 2.5]$)에서 동결 `D_train` 게이지 $(c_1, c_0)$ 그대로 측정한 `c5_extrap_abs_corr`, `c5_extrap_u_rmse`, `c5_extrap_k1_nmse`. 단, 다단계 훈련 궤적이 소량(약 0.5%–1.3%) 이 꼬리 영역에 진입할 수 있으므로 이를 순수 미관측 지지집합 외삽으로 과대 해석하지 않고 초기상태 꼬리 안정성 진단으로 구분해 보고한다.

## 6. 과학적 해석의 6단계 구분 원칙

결과 보고 시 아래 6가지를 엄격히 구분한다:
1. 목적함수에서 퇴화 표현에 양의 손실을 부과하는 것(수학 정리 N1–N2)
2. 실제 AdamW 비볼록 최적화에서 퇴화 정지점을 회피·탈출하는 것(두 초기화 궤적·실패율)
3. 관찰 가능 인증 게이트가 잘못된 표현의 승인을 거부하는 것(`ABSTAIN`)
4. 유효한 비퇴화 표현을 실제로 학습하는 것
5. 올바른 정규 좌표 $u$와 연산자 기울기 $\gamma_a$를 복원하는 것
6. OOD 방해변수·장기 합성·C5 감각 지지집합 외삽에서 연산 구조를 유지하는 것

DEH-CO-JEPA의 이중 여기 힌지와 첨도 규제는 확정 원리가 아닌 이번 실험의 검증 대상이며, 실제 결과를 바탕으로 후속 연구 방향을 독립 판단한다.
