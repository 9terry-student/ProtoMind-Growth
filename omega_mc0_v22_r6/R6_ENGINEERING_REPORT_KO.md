# ProtoMind-OMEGA v2.2 R6 — 전면적 실행 엔진 최적화 및 실험 인프라 완성 보고서

- 작성일: 2026-11-27 (Asia/Seoul)
- 엔진 ID: `omega_v22_r6_optimized_batched_engine`
- 기준선:
  - R5 Drive 아카이브: `18bW1OMAcZcTReCxP4UZJ4o4DkZRmz8Lb` (`SHA256_MANIFEST_R5.json` 17/17 일치 확인, 일체 무수정 보존)
  - GitHub 연구 브랜치: `9terry-student/ProtoMind-Growth` @ `research/protomind-next` (`eef2c55a8c11110cfa8f55550d908e91d746896c`)
  - 공식 실험 계약: `PM-OMEGA-MC0-V22-GPU-DEV-001` (10 arms × 4 families × 3 roots = 120 independent lifetimes × 64 blocks × 32 transitions = 2,048 steps/lifetime, `K_inner=3`, `create_graph=True`, FP32 deterministic / TF32 OFF)

---

## 1. 기존 R5의 실제 병목

전체 20개 실행 경로에 대한 초기/성숙 상태 분리 프로파일링([R6_BOTTLENECK_AUDIT_KO.md](R6_BOTTLENECK_AUDIT_KO.md))을 통해 R5의 실제 병목 6가지를 확정했다:

1. **순차 `B=1` P17 Post-hoc 실행 (`runner_r5.py`)**: 본학습 완료 후 16생애×4모드×2블록 + 디스크 체크포인트 저장(16회)/로딩(64회)을 `B=1`로 순차 실행. 성숙 `B=16` 배치 전체 시간의 **46.0% (`159.5s / 346.9s`)**, M6 `B=32`에서는 **55.5% (`414.0s / 745.7s`)**를 차지.
2. **연산자 DAG 2D `aten::index` 및 `adj.nonzero()` 폭증**: 성숙 `B=16` 1블록당 2D fancy indexing `33,694~37,916회` (`IndexBackward0`가 전체 CPU 시간의 11.9%), `adj.nonzero()` **`594~630회`** (CUDA에서 매번 강제 스트림 동기화 유발).
3. **2-GPU 정적 Round-Robin 부하 불균형 (`batches[i::2]`)**: 120-job 계약에서 **GPU 0 = 82 jobs vs GPU 1 = 38 jobs (53.7% 불균형)**, `B=2` 낙오 배치 2개, no-struct(`A2/A3`)와 full-struct(`M1..M4`) 혼합 패킹.
4. **Shadow Keep 매 블록 repack/clone 및 `M_ep` 포화 후 FIFO shift/clone**: 성숙 1블록당 `.clone()` `9,381~9,853회`, `M_ep` 포화 시 매 phase `16×21×2=672`회 FIFO 복사, Witness 매 inner step Python 루프+H2D 재전송+`k_ep/v_ep` 16배 중복 계산.
5. **체크포인트 직렬화 및 중단 복구 결함**: 매 16블록마다 256-dict Python 확장 및 8,192회 SHA-256 계산(`3.8~8.1s`), 배치 내 1개 생애만 진행 블록이 달라도 배치 전체를 블록 0부터 재초기화하는 결함, P17 중단 시 64블록 재실행 위험.
6. **Canary 2건 결함 및 실시간 진행률 부재**:
   - 결함 #1: `cuda_canary.py`의 삭제된 `runner_omega` import 참조.
   - 결함 #2: `omega_mc0_v22.load_checkpoint(..., map_location=device)`가 CPU-정규 `M_ep` 아카이브를 `cuda:0`으로 이동시켜 복원 후 신규 CPU `M_ep` 레코드와 혼합 시 `RuntimeError` 발생.
   - 배치 종료까지 출력 부재로 정상 실행과 정체(stall) 구별 불가.

---

## 2. 각 병목의 측정된 비용 (CPU 단일 스레드, 프로파일러 분리 실측)

| 병목 항목 | 워크로드 | R5 실측 비용 | R6 실측 비용 | 절감 / 가속 |
|---|---|---:|---:|---:|
| P17 Post-hoc (4모드) | `MATURE_2L1H_SHADOW B=16` | 159.50s | **7.77s** | **20.54x** |
| P17 Post-hoc (4모드) | `MATURE_M6_GCMP_SHADOW B=32` | 413.97s | **19.17s** | **21.59x** |
| Per-Job Checkpoint (1회, 전체 B) | `MATURE_2L1H_SHADOW B=32` | 8.07s | **1.34s** | **6.03x** |
| Independent Eval (2ep×64step+KO) | `MATURE_2L1H_SHADOW B=16` | 0.566s | **0.375s** | **1.51x** |
| Main Training (64블록) | `MATURE_2L1H_SHADOW B=32` | 238.56s | **168.47s** | **1.42x** |
| `aten::nonzero` / 배치 블록 | `MATURE_M6_GCMP_SHADOW B=16` | 630회 | **6회** | **105.0x ↓** |
| `aten::index` / 배치 블록 | `MATURE_M6_GCMP_SHADOW B=16` | 37,916회 | **579회** | **65.5x ↓** |
| `tensor.clone()` / 배치 블록 | `MATURE_2L1H_SHADOW B=16` | 9,381회 | **565회** | **16.6x ↓** |
| 2-GPU 120-job 부하 불균형 | 120-job DEV 계약 | 53.7% (82 vs 38) | **1.01%** | **53x 개선** |

---

## 3. 변경한 수학적·계산적 구현 (100% 수학적 동치, 과학적 불변조건 무변경)

1. **Full Batched P17 (`p17_batched.py`)**: 디스크 저장/로딩을 완전히 제거한 무-aliasing 인메모리 포크(`_slice_batched_state`) + `omega_block_batched`의 생애별 `override_basis_mode: List[str]` 및 `meta_mem_blocked_b` 마스크 도입. `(생애 × 개입모드)`를 단일 GPU 배치(기본 `P17_cap=64`)로 통합 실행하며 모드별 완료 콜백으로 중단 시 미완료 모드만 재개.
2. **Persistent Compact GPU Shadow Pool (`omega_mc0_v22_r6.py`)**: 활성 Shadow들을 단일 연속 `BatchedLifetimeState`로 GPU 상주 유지. 정상 쿨다운 블록에서 `_concat`/`_slice`/`.clone()` 완전 제거, 종료 시에만 compact 슬라이싱.
3. **`build_op_cache` 5-in-1 연산자 GEMM 융합 & 정적 DAG 엣지 캐시**:
   - 대수적 동치 변환: `V([x,1]) = W_V[:,:45]x + (W_V[:,45]+b_V)`, `W([x,1])`, `A(x)+B(a)`, `phi1(x)`, `mlp1([x,a])`의 `x_in` 선형 투영 5개를 `theta` 버전당 1회 단일 `[B, 6, 45, 46]` 전치 가중치로 융합.
   - Uniform-slot zero-copy view(`[:, s]`) 및 1D `index_select`로 2D `aten::index`/`IndexBackward0` 60배 축소.
   - `BatchedSlotMeta`에 정적 `parent_adj_cpu` 기반 `_edge_cache` 도입으로 핫루프 `.nonzero()` 100배 제거.
4. **Hoisted Recurrent & Fused Bi-GRU & Trimmed Transitions**:
   - `replay_posterior_batched`: `q_ep(e,a)+b`, `mem.ih(e,a)+b`를 17스텝 루프 밖 단일 GEMM으로 호이스팅, `(K_T, V)`를 `valid_domain_masked_gauge_loss_batched`에 공유.
   - `trajectory_context_batched`: forward/backward GRU를 `2*B` 단일 루프로 융합.
   - `forward_pairs_batched` (`k>1`) 및 `tau_t` 15스텝 FD에서 미사용 HOLD 연산·`disagreement`·`s_aug`·`live_outs` 계산 스킵.
   - `batched_functional_momentum`: 대수적 노름 항등식(`eff_norm = raw_norm * inv_scale`, `step_norm = lr * mom_norm`) 및 `active_theta_keys` 선택적 autograd.
5. **O(1) GPU Ring Buffer `M_ep` & GPU WitnessCache & 3×B Multi-Condition Eval**:
   - `RingBatchedMepBuffer`: 포화 시 FIFO 이동 없이 O(1) 벡터화 scatter append, 감사·스냅샷·SPAWN 시 정확한 시간순 인덱스 복원.
   - `WitnessCache`: PROMOTE/반례 변경 시에만 GPU 텐서 팩 갱신.
   - `evaluate_independent_batched`: normal/action-blocked/action-shuffled를 `3*B` 단일 배치로 실행 + 배치 `svdvals`.
6. **Transactional Checkpoint Manager & Device Placement Contract (`checkpoint_manager.py`, `cuda_canary_r6.py`)**:
   - 명시적 상태 기계(`INITIALIZED → TRAINING → TRAINING_COMPLETE → INDEPENDENT_EVAL_COMPLETE → P17_IN_PROGRESS → P17_COMPLETE → RESULT_COMMITTED`, `FAILED_RECOVERABLE`, `FAILED_CORRUPT`).
   - 2세대 원자적 커밋(`ckpt_current.pt` + `ckpt_prev.pt` + `state_meta.json`), 매 로드 SHA-256 검증, 손상 시 fail-closed.
   - 공식 Device Placement Contract(`load_single_checkpoint_safe` + `verify_single_state_device_contract`)로 Canary CPU/CUDA 혼합 결함 영구 해결.
7. **Cost-Aware LPT Scheduler & <=30s Live Telemetry (`scheduler_r6.py`, `telemetry_r6.py`)**:
   - 동질적 비용 계층 + 균등 분할 + `B_cap=32` (T4 15GB 기본) + 원자적 파일시스템 `SharedWorkQueue`.
   - 추가 CUDA sync 없는 블록 단위 진행률, 30초 heartbeat, JSONL 영구 로그, 비파괴 stall 경고.

---

## 4. 변경 전후 처리량 비교 (CPU 단일 스레드 실측, `r6_benchmark_report_cpu.json`)

### 4.1 동일 배치 크기 비교 (R5 vs R6)

| 워크로드 | B | R5 Train (`blk/s`) | R6 Train (`blk/s`) | Train 가속 | R5 E2E 64blk | R6 E2E 64blk | **E2E 가속** | P17 가속 | Ckpt 가속 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_NLL_Only` | 16 | 254.29 | 329.86 | 1.30x | 5.99s | 4.28s | **1.40x** | - | 1.75x |
| `A0_NLL_Only` | 32 | 402.46 | 506.25 | 1.26x | 8.79s | 6.28s | **1.40x** | - | 1.78x |
| `M3_JARIC` (초기) | 16 | 62.12 | 72.86 | 1.17x | 19.68s | 15.36s | **1.28x** | - | 2.82x |
| `M3_JARIC` (초기) | 32 | 98.42 | 120.41 | 1.22x | 26.82s | 19.49s | **1.38x** | - | 2.81x |
| **`MATURE_2L1H_SHADOW`** | 16 | 6.04 | 8.36 | **1.38x** | 346.88s | 134.85s | **2.57x** | **20.54x** | **5.47x** |
| **`MATURE_2L1H_SHADOW`** | 32 | 8.59 | 12.16 | **1.42x** | 597.65s | 193.25s | **3.09x** | **20.02x** | **6.03x** |
| **`MATURE_M6_GCMP_SHADOW`** | 16 | 4.60 | 6.42 | **1.40x** | 449.46s | 174.03s | **2.58x** | **20.86x** | **5.78x** |
| **`MATURE_M6_GCMP_SHADOW`** | 32 | 6.93 | 9.52 | **1.37x** | 745.66s | 242.95s | **3.07x** | **21.59x** | **5.95x** |

### 4.2 기본 운영 설정 비교 (`R6 B=32` vs `R5 B=16`, 단일 워커 CPU 기준)

| 워크로드 | R5 `B=16` (`lt/hr`) | R6 `B=32` (`lt/hr`) | **단일 워커 E2E 가속** | 2-GPU 동적 스케줄링 반영 예상 (해석) |
|---|---:|---:|---:|---|
| `A0_NLL_Only` | 9,611.1 | 18,354.5 | **1.91x** | R5 53.7% 불균형→1.01% 해소로 추가 ~1.3~1.4x |
| `M3_JARIC` (초기) | 2,926.4 | 5,910.6 | **2.02x** | 동상 |
| **`MATURE_2L1H_SHADOW`** | **166.1** | **596.1** | **3.59x** | **~5.0x+ 기대 (T4 CUDA 실측으로 확정)** |
| **`MATURE_M6_GCMP_SHADOW`** | **128.2** | **474.2** | **3.70x** | **~5.2x+ 기대 (T4 CUDA 실측으로 확정)** |

---

## 5. 기계적 검증 결과 (`r6_verification_report_cpu.json` — 전 항목 `ALL_PASS`, 183.59초)

| 검증 ID | 항목 | 사전 허용 기준 | 실측 결과 | 판정 |
|---|---|---|---|---|
| **V1** | B=1 vs R4/R5 (`A0, A2, M3, M6, coupled_e3`) | `B_loss < 1e-4`, `theta < 2e-3` | `B_loss <= 1.79e-7`, `theta <= 3.49e-4` | **PASS** |
| **V2** | B=2,4,8,16 vs 순차 R4 | 동일 FP32 기준 | `B_loss <= 2.38e-7`, `eta <= 8.34e-7` | **PASS** |
| **V3** | Core(`theta`) & Meta(`eta`) gradient (FP64) | `< 1e-11` | Core `1.33e-15`, Meta `6.94e-18` | **PASS** |
| **V4/V5** | FP64 2차 FD (`total eta`, `H_eta`, `GCMP`) | `< 1e-8` | `1.45e-11`, `3.60e-12`, `7.08e-11` | **PASS** |
| **V6** | 이질적 토폴로지(`[0/0,0/1,1/1,2/1]`, FP64) | `< 1e-11` | `B_loss=2.22e-16`, `theta=1.11e-16`, `ko=2.22e-16` | **PASS** |
| **V7** | Persistent Shadow Pool 항등성 & 부분 compaction | `< 1e-12` / `< 1e-11` | Keep-vs-Keep `0.0`, `zeta=2.78e-17`, compaction OK | **PASS** |
| **V8** | 생애 간 누출 검사 (V8a FP32 / V8b FP64) | `0.0` / `< 1e-12` | V8a `0.0`, V8b `1.11e-16` | **PASS** |
| **V9** | 순열 / 부분집합 / **동적 mid-run batch refill** | `<= 1e-5` | perm `0.0`, sub `2.98e-8`, refill `2.98e-8` | **PASS** |
| **V10** | Batched & Compact 체크포인트 (쿨다운 중) | `0.0` | 둘 다 `0.0` 비트 일치 | **PASS** |
| **V11** | M5 연속성, M8 캐시 Witness + **Base M1~M12** | `< 1e-12`, `MECHANICAL_PASS` | M5 `0.0`, M8 `4.32e-33`, Base M1~M12 `PASS` | **PASS** |
| **V12** | 자율 SPAWN/PROMOTE/Shadow (기계적 경로) | R5 일치 | R5 `(10,7,17)` == R6 `(10,7,17)` | **PASS** |
| **V13** | **Batched P17 vs R5 순차 P17** (이질 토폴로지) | `< 1e-4`, 불변, RNG 격리 | **`B_loss=0.0`, `eval_nll=0.0`**, 불변 & RNG 격리 OK | **PASS** |
| **V14** | **R5→R6 체크포인트 이전** (13요소 + 3블록) | `< 1e-4`, `topo=True` | 13/13 일치, `B_loss=5.96e-8`, `eval=0.0` | **PASS** |
| **V15/16/21** | P17 중단 재개, 불균등 블록 복구, 손상 거부 | 재실행 0, fail-closed | 전 항목 통과 (prev-gen 복구 + 이중손상 거부) | **PASS** |
| **V17/18** | Canary import 무결성 + 혼합장치 회귀 | `PASS` | `cuda_canary_r6` + single mixed-device `PASS` | **PASS** |
| **V19** | 2-GPU LPT 스케줄러 & 동시 `SharedWorkQueue` | 불균형 `<20%`, 중복 0 | **1.01% 불균형**, 13/13 동시 claim 무결 | **PASS** |
| **V20** | 읽기 전용 `D_eval` & RNG 격리 | 100% 불변 | 파라미터·시계·M_ep·RNG 모두 불변 | **PASS** |
| **V22** | **Ring Buffer wrap-around (FP64) & SVD 감사** | `< 1e-11`, `< 1e-10` | `B_loss=4.44e-16`, `M_ep=1.11e-16`, `SVD=5.00e-16` | **PASS** |

> 참고: V12는 완화된 임계값(`delta_prom=-1.0`)으로 자율 경로를 시험하는 기계적 검증이며 과학적 지식 발견 성과가 아니다. 또한 기존 R5 CUDA `ALL_PASS` 기록(916.86s)은 원시 JSON 미확보 상태의 로그 기반 증거이며, R6 최초 CUDA 검증은 노트북 Cell 2에서 새로 수행해야 한다.

---

## 6. 검증하지 못한 경로 (정직한 범위 보고)

1. **실제 Kaggle Tesla T4×2 CUDA 실행**: 로컬에 CUDA PyTorch가 미설치되어 실제 CUDA 커널 런치 수, T4 VRAM 피크, T4 `nvidia-smi` GPU 사용률, CUDA 결정성, 2-GPU 실측 makespan, CUDA OOM 경로는 미실측 상태다.
2. **기존 Kaggle 세션의 R5 실제 파일 16+48개에 대한 직접 변환**: Kaggle 세션 디스크에 에이전트가 직접 접근할 수 없으므로, 합성 R5 성숙 체크포인트로 V14를 검증했고 실제 세션 파일은 노트북 Cell 1/Cell 7로 처리한다.

---

## 7. 기존 R5 체크포인트 재사용 가능 여부

상세 분석은 [R6_CHECKPOINT_MIGRATION_REPORT_KO.md](R6_CHECKPOINT_MIGRATION_REPORT_KO.md) 참조.
- **기술적 이전**: 13개 상태 구성요소 무손실 이전 및 continuation 동등성(`5.96e-8`) 검증 완료.
- **과학적 권고**: 기존 R5 자산은 Cell 1(`RECOVERY_EXPORT`)로 Google Drive에 완전 보존하되, 공식 120-job DEV는 단일 엔진·배치 정책(`R6_NATIVE`, `B_cap=32`) 일관성을 위해 R6에서 새로 완주하는 것을 권장한다. 혼합이 필요한 경우에도 `R5_HISTORICAL` / `R5_TO_R6_MIGRATED` / `R6_NATIVE`를 절대 합산하지 않고 분리 보고한다.

---

## 8. 남아 있는 문제

1. **PyTorch Eager 2차 미분 디스패치 바닥선**: 성숙 `B=16` 블록당 약 `200k` aten op이 남으며, `create_graph=True` + 동적 구조 + 결정성 계약 하에서 안전하게 추가 융합하려면 향후 커스텀 C++/Triton double-backward 커널 또는 `no_grad` 구간 선택적 `torch.compile` 검증이 필요하다.
2. **`M5`/`M6` 소규모 버킷 (`coupled_e3` 3개)**: 공식 계약상 `obs_dim=2` × 3 roots = 3개 job만 존재하므로 `B=3`으로 실행되는 것은 계약 구조상의 하한이다(단, 동적 LPT 큐가 마지막에 두 GPU에 병렬 배정하여 유휴 시간을 최소화).

---

## 9. 전체 GPU DEV 실행 방법 (Kaggle T4×2)

1. `PM_OMEGA_MC0_V22_GPU_DEV_R6.ipynb`를 Kaggle(가속기: **GPU T4 × 2**, 인터넷 ON 또는 rclone 사용 시 Secret `RCLONE_CONF_B64` 연결)에 업로드한다.
2. **(최초 1회 — 기존 R5 세션 보존 시)** Cell 0에서 `EXECUTION_MODE = 'RECOVERY_EXPORT'`로 설정 후 Cell 0→Cell 1 실행하여 기존 R5 16결과+48체크포인트를 Drive로 백업한다.
3. **(기본 공식 실행)** Cell 0에서 `EXECUTION_MODE = 'QUICK_START'`(기본값, `BATCH_SIZE = 'auto'`→T4 `B=32`, `P17_BATCH_SIZE = 64`, `HEARTBEAT_SEC = 30.0`) 확인 후 전체 셀 실행:
   - Cell 0: 번들 SHA-256 검증 해제
   - Cell 1: 미백업 R5 디렉터리 존재 시 자동 보존
   - Cell 2: CUDA V1..V22 + M1..M12 검증(최초 1회 후 `r6_validation_cache` 재사용) + Dual-GPU Canary (`cuda_canary_r6.py`)
   - Cell 3: 기본 비활성 (`PERFORMANCE_PROFILE` 모드에서만 R5 vs R6 CUDA 프로파일러 실행)
   - Cell 4: 격리된 4블록 Smoke 실행
   - Cell 5: Full 120-job GPU DEV 실행 (2×T4 동적 LPT 큐 + 실시간 `[PROGRESS]`/`[HEARTBEAT]`/`[P17]` 출력)
   - Cell 6: 결과 ZIP SHA-256 무결성 검증 및 Google Drive 자동 업로드

---

## 10. 중단·재개·부분 결과 보존 방법

- **중단 시**: R6는 매 `ckpt_every=16` 블록마다 2세대 원자적 체크포인트(`ckpt_current.pt` + `ckpt_prev.pt` + `state_meta.json`)를 기록하고, P17 개입 모드 완료마다 즉시 메타데이터를 갱신한다.
- **재개 시**: Cell 0에서 `EXECUTION_MODE = 'RESUME'`로 설정 후 실행하면:
  - `RESULT_COMMITTED` 생애는 100% 건너뜀(불변).
  - `P17_IN_PROGRESS` / `INDEPENDENT_EVAL_COMPLETE` 생애는 64블록 학습을 전혀 재실행하지 않고 미완료 P17 모드만 배치 실행.
  - 서로 다른 진행 블록(예: 16 vs 32 vs 48)을 가진 생애는 `(bucket, cur_j)`로 자동 분리되어 이미 완료한 블록을 단 1블록도 버리지 않음.
  - `ckpt_current.pt`가 쓰기 중 손상되었더라도 검증된 `ckpt_prev.pt`로 자동 복구하며, 둘 다 손상된 경우 조용히 덮어쓰지 않고 `FAILED_CORRUPT`로 fail-closed 중단.
- **부분 결과 즉시 추출**: 언제든지 `EXECUTION_MODE = 'EXPORT_PARTIAL'`로 Cell 6을 실행(또는 CLI `python runner_r6.py --out-dir ... --export-partial`)하면 완료된 `result.json`, 진행 중 체크포인트, `telemetry_worker_*.jsonl`, `SHA256_MANIFEST_PARTIAL_*.json`이 단일 검증 ZIP으로 생성·업로드된다.
