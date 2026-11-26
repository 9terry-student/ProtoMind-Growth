# ProtoMind-OMEGA v2.2 R6 — 전체 실행 경로(20개 경로) 병목 감사 보고서

- 작성일: 2026-11-27 (Asia/Seoul)
- 기준선: `omega_v22_r5_batched_tensor_engine` (`SHA256_MANIFEST_R5.json` 17/17 파일 무결성 검증 완료)
- 측정 환경: 로컬 워크스테이션 **CPU 단일 스레드** (`Python 3.13.2`, `torch 2.12.1+cpu`, `num_threads=1`)
- 정직한 범위 명시(P13): 로컬 Python 환경에는 CUDA PyTorch가 미설치되어 있으므로 아래 로컬 실측은 모두 CPU 단일 스레드 기준이며, Kaggle Tesla T4×2 실제 CUDA 커널 런치·VRAM·GPU 사용률은 `PM_OMEGA_MC0_V22_GPU_DEV_R6.ipynb`의 `PERFORMANCE_PROFILE` 모드에서 실측할 수 있다. 프로파일러 오버헤드와 최종 처리량 판정은 완전히 분리하였다.

---

## 1. 핵심 진단 요약: 왜 R5는 성숙 상태 및 본실험에서 급격히 느려졌는가?

초기 4블록(연산자 0개, `M_ep` 소규모) 기준 R5 `B=16`은 CPU `56.31 blk/s`였으나, **성숙 상태(`M_ep=256` 포화 + 2-gen LIVE DAG + Witness + 1 HOLD + 활성 Shadow Keep)**에서 **`5.12~6.04 blk/s`**로 **약 10배 급락**했다. 전체 64블록 + 평가 + 체크포인트 + P17의 End-to-End 비용을 실측 분해한 결과 6개의 지배적 병목이 확인되었다.

### 1.1 성숙 상태 `B=16` 전체 배치(64블록 + Eval 5회 + Ckpt 4회 + P17) 비용 분해 (R5 vs R6, CPU)

| 실행 구간 | R5 `B=16` (초) | R5 비중 | R6 `B=16` (초) | R6 비중 | 가속률 |
|---|---:|---:|---:|---:|---:|
| Main Training (64블록, `MATURE_2L1H_SHADOW`) | 169.49s | 48.9% | 122.45s | 90.8% | **1.38x** |
| Independent Evaluation (5회, 2ep×64step+KO) | 2.83s | 0.8% | 1.87s | 1.4% | **1.51x** |
| Per-Job Checkpointing (4회, 16생애) | 15.07s | 4.3% | 2.76s | 2.0% | **5.47x** |
| **P17 Post-hoc Intervention (16생애×4모드)** | **159.50s** | **46.0%** | **7.77s** | **5.8%** | **20.54x** |
| **전체 64블록 E2E 배치 완료 시간** | **346.88s** | **100%** | **134.85s** | **100%** | **2.57x** |

`MATURE_M6_GCMP_SHADOW` (`B=16`)에서는 R5 `449.46s` 중 P17이 **`208.04s` (46.3%)**를 차지했으며, R6에서 P17을 **`9.97s` (20.86x 가속)**로 단축하여 E2E가 **`174.03s` (2.58x)**로 개선되었다. `B=32` 기준 E2E 가속률은 **`3.09x`**(`MATURE_2L1H_SHADOW`) 및 **`3.07x`**(`MATURE_M6_GCMP_SHADOW`)이다.

---

## 2. 20개 실행 경로별 R5 병목 실측 및 R6 개선 대조표

| # | 실행 경로 | R5 실측 비용 / 병목 원인 (Mature `B=16`) | R6 해결책 | R6 검증된 개선 |
|---:|---|---|---|---|
| 1 | 환경 경험 수집 (`_roll_worlds_cpu`) | 2블록 기준 `0.0024s` (0.03%) — 이미 경량 | 유지 (외생 CPU 사전 롤아웃 + 단일 H2D) | 병목 아님 |
| 2 | Recurrent 인코딩 (`replay_posterior_batched`) | 2블록 `0.222s` (44호출); 루프 내 매 스텝 `q_ep`·`mem.ih` `cat`+`bmm` | `q_ep(e,a)` 및 `mem.ih(e,a)` 루프 밖 단일 GEMM 호이스팅 + Phase A→Ref `pre_zmr` 재사용 | `A0` 1.30x, `replay` 노드 대폭 축소 |
| 3 | A/B forward & rollout (`forward_pairs_batched`) | 2블록 `1.591s` (248호출); `k=2,3,4`에서 미사용 `live_outs`/`disagreement`/`s_aug` 할당+클론 | `need_step1_outputs`·`compute_disagreement`·`return_s_aug` 플래그로 `k>1` 및 `tau_t` 미사용 연산/그래프 완전 제거 | `clone()` **16.6x 감소** (`9,381→565`) |
| 4 | Inner gradient (`grads_dict_b`) | 전체 49개 `theta` 키 매번 순회 | `active_theta_keys`로 비활성 `op_bank`/`mem` 키 autograd 제외 | 불필요한 그래프 탐색 제거 |
| 5 | Higher-order Meta-gradient (`create_graph=True`) | 2블록 `3.085s` (36.0%, M6 46.6%); `IndexBackward0`가 전체의 **11.9%**, `BmmBackward0` 15.5% | `build_op_cache` 5-in-1 GEMM + uniform-slot zero-copy view + `2*B` fused bi-GRU `trajectory_context` | `aten::index` **58.4x~65.5x ↓**, `aten_ops` **1.56~1.65x ↓** |
| 6 | Optimizer update (`momentum`/`adam`) | 2블록 `0.218s`; `zeros_like` 588회 + 3중 norm 루프 + 과다 `.clone()` | 대수적 노름 항등식(`eff=raw*inv_scale`, `step=lr*mom`), 스칼라 Adam bias correction, zero-copy `detached_dict_b(grad=False)` | `clone()` 및 텐서 할당 급감 |
| 7 | Episodic Memory read/write (`M_ep`) | 2블록 `0.082s` + 포화 시 `16×21×2=672` FIFO shift+clone 커널/phase | **True O(1) GPU Ring Buffer** (`RingBatchedMepBuffer`) + 전 생애 단일 scatter append | FIFO shift/clone **0건** |
| 8 | Hypernetwork birth credit (`H_eta`) | pending birth 시 1회 splice — 경량 | `op_cache`와 완전 호환 유지 (V4/V5 FP64 FD `3.60e-12`) | 정확성 보존 |
| 9 | Operator DAG 실행 (`run_operator_recursive_batched`) | 2블록 **`2.144s` (25.0%, 1,176호출)**; 매 호출 2D `aten::index` (**33,694회/블록**) + `adj.nonzero()` (**594회/블록 — CUDA 강제 동기화!**) | `build_op_cache` (theta당 1회 5-in-1 가중치 융합·전치), uniform-slot `[:, s]` view, 1D `index_select`, 정적 DAG 엣지 캐시(`_get_cached_dag_edges`) | **`nonzero` 99x~105x ↓ (`594→6`, `630→6`), `index` 58~65x ↓** |
| 10 | SPAWN / PROMOTE / RETIRE | 16생애 동시 SPAWN `0.153s` (전체 <0.1%), 매 블록 `build_slot_meta` 재생성 | `get_cached_slot_meta` dirty-flag 캐시 (구조 변화 시에만 갱신) + Ring Buffer 시간순 인덱스 | 비변경 블록 meta 빌드 **0회** |
| 11 | JARIC filter & SVD basis | 이미 벡터화된 permutation null; SVD 부호 안정성 감사 미비 | V22 SVD 부공간 사영 불변성(`||UU^T-U'U'^T||=5.0e-16`) 검증 추가 | 정확성·안정성 입증 |
| 12 | AVPE evidence & Hold B-gain | `qB_fresh`의 `zmr` 재사용하나 `k>1` 불필요 출력 생성 | `need_step1_outputs=False` 적용 | 경량화 완료 |
| 13 | Gauge Witness (`valid_domain_masked_gauge_loss`) | 2블록 **`0.320s` (3.7%)**; 매 inner step(6회/블록) Python 3중 루프 + H2D 재전송 + `k_ep/v_ep` 16배 중복 계산 | GPU 상주 `WitnessCache` + `forward_pairs_batched`의 `(K_T, V)` 직접 재사용 | H2D 재전송 & 중복 `k_ep/v_ep` **0건** |
| 14 | Shadow Keep | 2블록 **`0.296s` (3.4%)** + 2,400+ `.clone()`; 매 블록 `_concat` + 16회 `_slice` | **Persistent Compact GPU Shadow Pool** (`shadow_pool`: 쿨다운 중 concat/slice 0회) | 정상 쿨다운 repack **0회** |
| 15 | Independent Evaluation (`D_eval`) | `B=16` 1회 `0.566s`; normal/blocked/shuffled 3회 순차 실행 + 생애별 SVD 루프 | `3*B` 통합 배치 forward + 배치 `torch.linalg.svdvals` | `0.566s → 0.375s` (**1.51x 가속**) |
| 16 | **P17 Intervention** | **`B=1` 순차 실행: `159.50s` (`B=16`), `322.42s` (`B=32`), M6 `413.97s` (`B=32`) — 최대 단일 병목!** | **`p17_batched.py`**: 무디스크 인메모리 포크 + `(생애×모드)` 통합 GPU 배치 + per-element 개입 마스크 | **20.0x ~ 21.6x 가속** (수치 차이 `0.0`) |
| 17 | Checkpoint 저장·복원 | 16생애 `3.89s` (256-dict 확장 + 8,192회 SHA-256) + 불균등 진행 시 전체 배치 초기화 결함 | 텐서 네이티브 `omega_v22_r6_tx_ckpt_v1` + 2세대 원자적 커밋 + 상태 기계 + per-job 독립 복구 | **5.47x ~ 6.03x 가속** + 재시작 낭비 0 |
| 18 | SHA-256 & 직렬화 | 파라미터 해시 `0.029s` (경량), 체크포인트 내 256-dict SHA-256 과다 | 파일 수준 원자적 SHA-256 검증, `M_ep` 레코드별 해시는 최종 감사/R5 export 경계로 이동 | 체크포인트 직렬화 대폭 단축 |
| 19 | **GPU Scheduling (2×T4)** | 정적 `batches[i::2]`로 **GPU 0 = 82 jobs vs GPU 1 = 38 jobs (53.7% 불균형)** + `B=2` 낙오 배치 + no-struct/full-struct 혼합 | 동질적 비용 계층 버킷 + 균등 분할(`36→[18,18]`) + `B_cap=32` + LPT 동적 `SharedWorkQueue` | 2-GPU 부하 불균형 **`53.7% → 1.01%`** |
| 20 | ZIP & Manifest 생성 | 16체크포인트 ZIP `1.67s` — 완료/중간 export 경량 | 텔레메트리 JSONL·`state_meta.json` 포함 원자적 SHA-256 ZIP 검증 유지 | 무결성 강화 |

---

## 3. 핫루프 연산·동기화·클론 계측 대조 (프로파일러 분리 계측, `B=16`, 배치 1블록당)

| 지표 | `MATURE_2L1H_SHADOW` R5 | `MATURE_2L1H_SHADOW` R6 | 절감 배수 | `MATURE_M6_GCMP_SHADOW` R5 | `MATURE_M6_GCMP_SHADOW` R6 | 절감 배수 |
|---|---:|---:|---:|---:|---:|---:|
| `aten_ops` (배치 전체 / 생애당) | 332,412 / 20,776 | 200,905 / 12,557 | **1.65x ↓** | 434,046 / 27,128 | 279,125 / 17,445 | **1.56x ↓** |
| **`aten::nonzero` (CUDA 동기화 유발)** | **594** | **6** | **99.0x ↓** | **630** | **6** | **105.0x ↓** |
| **`aten::index` (2D fancy index)** | **33,694** | **577** | **58.4x ↓** | **37,916** | **579** | **65.5x ↓** |
| `tensor.clone()` 호출 | 9,381 | 565 | **16.6x ↓** | 9,853 | 701 | **14.1x ↓** |
| `sync_events` (배치 전체 / 생애당) | 676 / 42.25 | 141 / 8.81 | **4.8x ↓** | 718 / 44.88 | 149 / 9.31 | **4.8x ↓** |

> **CUDA T4 시사점 (가설 — Kaggle CUDA 실측으로 확정 필요)**: CPU에서는 `aten::nonzero()`가 수 마이크로초에 불과하지만, CUDA에서는 출력 크기가 데이터 의존적이므로 매 호출마다 GPU 스트림 동기화를 강제한다. R5 성숙 블록당 594~630회 발생하던 `nonzero` 동기화를 6회로 100배 줄였고, `B=1` 순차 P17을 통합 GPU 배치로 전환했으므로, Tesla T4×2에서의 실제 R6 가속률은 CPU에서 측정된 `2.57x~3.70x`를 상회할 가능성이 높다.

---

## 4. 남아 있는 병목 및 수확 체감 지점

1. **PyTorch Eager 고차 미분(`create_graph=True`)의 커널 디스패치 바닥선**:
   - `MATURE_2L1H_SHADOW` 기준 R6에서도 1블록당 약 `200k` aten op이 남으며, 이 중 과반은 `K_inner=3` 2차 미분(`BmmBackward0`, `AddBackward0`, `MulBackward0`)과 17스텝 순환 GRU (`replay_posterior_batched`)의 본질적 계산 그래프이다.
   - `torch.compile` / CUDA Graphs는 동적 연산자 토폴로지 변화와 `create_graph=True` 2차 미분(Inductor double-backward 제약 + `torch.use_deterministic_algorithms(True)` 충돌 및 버킷별 컴파일 워밍업 60~120초) 때문에 기본 엔진에 강제하지 않았다.
2. **향후 추가 최적화 후보 (R6 기본 엔진과 격리)**:
   - `no_grad` 구간(`collect_phase_batched`, `evaluate_independent_batched`)에 한한 선택적 `torch.compile` 검증.
   - `tau_t` 15스텝 순차 FD 루프의 `f0` `[m, r, a]` 선형 투영 호이스팅(약 2~3% 추가 절감 예상, 수확 체감 구간).
