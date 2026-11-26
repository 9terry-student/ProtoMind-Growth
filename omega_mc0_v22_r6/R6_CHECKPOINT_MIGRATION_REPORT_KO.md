# ProtoMind-OMEGA v2.2 R5 → R6 자산 보존, 체크포인트 이전 및 과학적 분리 보고서

- 작성일: 2026-11-27 (Asia/Seoul)
- 관련 도구: `migrate_r5_to_r6.py`, `checkpoint_manager.py`, `PM_OMEGA_MC0_V22_GPU_DEV_R6.ipynb` (Cell 1, Cell 7)

---

## 1. 기존 Kaggle R5 자산 현황 및 접근 범위 (정직한 보고)

- 연구자가 Kaggle Tesla T4×2 세션에서 중단 직전 확보한 자산 위치:
  - 작업 디렉터리: `/kaggle/working/omega_v22_r5_batched/`
  - 결과 디렉터리: `/kaggle/working/omega_v22_r5_batched/gpu_dev_r5_out/full/`
  - 확보 현황(연구자 보고): 완료 결과 `16 / 120`, 체크포인트 `48`개, 중단 약 12초 전 최근 체크포인트 갱신.
- **접근 범위 명시**: 에이전트는 연구자의 Kaggle 런타임 작업 디렉터리(`/kaggle/working/...`)에 직접 접근할 수 없다. 따라서 해당 파일을 직접 읽었다고 주장하지 않으며, 연구자가 기존 Kaggle 세션에서 **읽기 전용으로 안전하게 보존·아카이브·Drive 업로드**할 수 있는 실행 셀을 제공한다.

---

## 2. 기존 R5 자산 보존 절차 (Kaggle Cell 1 — `RECOVERY_EXPORT`)

`PM_OMEGA_MC0_V22_GPU_DEV_R6.ipynb`의 Cell 0에서 `EXECUTION_MODE = 'RECOVERY_EXPORT'`로 설정하고 Cell 0→Cell 1을 실행하면(또는 어떤 모드에서든 기존 R5 디렉터리가 미아카이브 상태로 감지되면 자동 실행):

1. `/kaggle/working/omega_v22_r5_batched/`를 **일체 수정·삭제하지 않고** 다음 전체 항목을 단일 ZIP(`PM_OMEGA_V22_R5_RECOVERY_ARCHIVE_<UTC>.zip`)으로 보존한다:
   - `run_plan.json`
   - 모든 완료 `result.json` (16개)
   - 모든 `ckpt_latest.pt` (48개)
   - CUDA 검증 리포트 (`r5_bench_reports/*`)
   - Canary 패치 감사(`r5_working_cuda_canary_sha256` vs 원본 R5 매니페스트 해시 `22e89b9a...` 대조)
   - 실제 사용된 모든 `.py`/`.json`/`.md` 소스 및 `GPU_DEV_CONTRACT.json`
   - 실행 로그 및 전 파일 `RECOVERY_SHA256_MANIFEST.json`
2. Kaggle Secret `RCLONE_CONF_B64`가 설정되어 있으면 `gdrive:ProtoMind-Archive/omega_mc0_v22_r6/kaggle_runs/r5_recovery_archives/`로 자동 업로드하고 원격 파일 크기를 readback 검증한다.

---

## 3. R5 → R6 체크포인트 이전(Migration) 13개 구성요소 검증 결과

`migrate_r5_to_r6.py`는 R5 단일 체크포인트(`ckpt_latest.pt`)를 **Device Placement Contract**(`load_single_checkpoint_safe`, CPU 선로드 후 장치 라우팅)로 안전하게 읽어 다음 13개 과학적 상태 항목을 전수 대조한다:

1. 모델 파라미터 `theta` (`param_hash` 일치)
2. 메타 네트워크 `eta` (`param_hash` 일치)
3. 구조 정책 네트워크 `zeta` (`param_hash` 일치)
4. Optimizer 상태 (`v_theta` 해시, `adam_eta`/`adam_zeta` step counters 및 모멘트)
5. 생애 순환 상태 (`u`, `c`, `boundary_o/i/a/m`)
6. `M_ep` 길이, 시간순 순서 및 원본 기억 `sha_m` (첫/마지막 레코드 포함)
7. 환경 상태 `world` (`clock`, hidden state, `rng`/`arng` 상태)
8. Operator 토폴로지(`status`, `creation_id`, `callable_parents`, `live_scale`, `mu/inv_var`)
9. Gauge Witness (`y_ref`, `J_a_ref`, `mask`, `ce_hits`)
10. Shadow Keep 상태 (`shadow` 재귀 상태, `shadow_remaining`, `shadow_action_meta`, loss 누적)
11. C2 Replay `own_anchors` (A/B trace 및 `M_ep_snap`)
12. AVPE evidence (`avpe_wealth`, `avpe_steps`, `recent_b_gains`, `episode_gains`)
13. 진행 단계(`j`, `outer_count`) 및 누적 텔레메트리(`eval_curve`, `funnel`, `telemetry`)

### 3.1 동일 체크포인트에서의 R5 vs R6 Continuation 직접 비교 (V14 실측, CPU FP32)

성숙 상태(LIVE+Witness+HOLD+활성 Shadow 쿨다운 중)에서 생성된 R5 체크포인트로부터 R5 continuation과 R6 continuation을 3블록 직접 비교한 결과(`r6_verification_report_cpu.json: V14_r5_to_r6_migration`):

| 지표 | 실측값 | 허용 기준 | 판정 |
|---|---:|---:|---|
| 13개 상태 구성요소 무손실 대조 | 13/13 일치 | 100% 일치 | **PASS** |
| 3블록 continuation `max_B_loss_diff` | `5.96e-08` (Block 4: `0.0`, Block 5: `5.96e-8`, Block 6: `0.0`) | `< 1e-4` | **PASS** |
| `max_theta_diff` | `5.96e-08` | `< 2e-3` | **PASS** |
| `max_eta_diff` | `3.14e-08` | `< 2e-4` | **PASS** |
| Post-continuation `eval_loss_diff` | `0.0` | `< 1e-4` | **PASS** |
| 이산 구조 정책 및 토폴로지 일치 | `True` (`COOLDOWN → KEEP → KEEP`) | `True` | **PASS** |

또한 Ring Buffer wrap-around 장기 비교(V22, FP64 10블록, `M_cap=24`)에서도 `B_loss` 차이 `4.44e-16`, 시간순 `M_ep` 차이 `1.11e-16`, SVD 부공간 사영 차이 `5.00e-16`으로 수학적 동등성을 입증했다.

---

## 4. 과학적 증거 등급 분리 및 재사용 판단 권고

기계적·수치적 동등성이 위와 같이 검증되었더라도, **보존**과 **공식 본실험 합산**은 엄격히 분리해야 한다:

| 증거 등급 (`provenance_tag`) | 정의 | 공식 R6 DEV 결과 합산 여부 |
|---|---|---|
| `R5_HISTORICAL` | R5 엔진에서 이미 완료된 16개 `result.json` 및 원본 로그 | **합산 금지** (독립 역사적 대조 자산으로 보존) |
| `R5_TO_R6_MIGRATED` | R5 미완료 체크포인트에서 R6로 이전·재개한 생애 (Cell 7 opt-in) | **별도 디렉터리 격리** (`gpu_dev_r6_migrated_from_r5/`), R6 native와 무분별 합산 금지 |
| `R6_NATIVE` | R6 엔진에서 블록 0부터 64까지 일관된 배치 정책(`B_cap=32`, LPT 큐)으로 완주한 공식 120-job 실행 | **공식 R6 개발 증거로 채택** |

### 연구자 권고안
1. **1단계 (필수)**: 기존 Kaggle 세션에서 `EXECUTION_MODE = 'RECOVERY_EXPORT'`(Cell 1)를 먼저 실행하여 R5의 16개 완료 결과와 48개 체크포인트를 Google Drive로 완전 보존한다.
2. **2단계 (권장)**: 공식 120-job DEV 실험은 엔진·배치 구성(`B_cap=32`) 일관성과 100% 단일 provenance 확보를 위해 **`R6_NATIVE` (`EXECUTION_MODE = 'QUICK_START'`)로 깨끗하게 새 실행**할 것을 권장한다. R6의 예상 120-job 실행 시간이 R5 대비 대폭 단축(E2E 2.57x~3.70x + 2-GPU 1.01% 균형)되므로 혼합 provenance 리스크를 감수할 필요가 없다.
3. **3단계 (선택)**: 기존 48개 체크포인트의 이어달리기 검증이 별도로 필요할 때만 Cell 7의 `MIGRATE_R5_TO_R6 = True`를 활성화하여 격리 디렉터리에서 실행한다.
