# ProtoMind-OMEGA v2.3-RPC (RKG-002) — Kaggle Tesla T4×2 GPU 실행 및 중단 복구 가이드

- 대상 노트북: `PM_OMEGA_V23_RKG002_GPU_DEV.ipynb` (코드 셀 5개, 마크다운 셀 0개 — 연구 헌법 §10 준수)
- 실행 대상: **RKG-002 사전 등록 DEV 100생애** (`DEV roots 51001..51004` + `novel_coupled_probe_A` 전용; 확증 시드 `62001..62012` 및 `novel_coupled_probe_B_confirm`은 코드 레벨에서 차단)
- CUDA 실행 상태: 로컬 환경은 CPU-only (`PyTorch 2.12.1+cpu`)이므로 **실제 CUDA 검증 및 GPU DEV 실행은 아직 `NOT_EXECUTED` 상태**다.

---

## 1. Kaggle 환경 설정
1. Kaggle 새 노트북에 `PM_OMEGA_V23_RKG002_GPU_DEV.ipynb` 업로드.
2. **Accelerator**: `GPU T4 x2` 선택 (FP32 결정론 모드, TF32 비활성).
3. **Google Drive 자동 백업 (선택)**: Kaggle Add-ons → Secrets에 `RCLONE_CONF_B64` (base64 인코딩된 `rclone.conf`) 등록.
   - 시크릿을 등록하지 않아도 노트북은 실패하지 않으며, 모든 결과 ZIP을 `/kaggle/working/` 루트에 자동 노출하여 Kaggle `Save Version` 또는 수동 다운로드로 보존한다.
   - 코드와 노트북 내부에는 어떠한 인증 토큰·비밀키도 하드코딩하지 않았다.

---

## 2. 실행 모드 전환 (`Cell 0`의 `EXECUTION_MODE`)
| 모드 | 용도 | 실행 흐름 |
|---|---|---|
| **`'GPU_DEV'` (기본값)** | 본격 100생애 GPU DEV 실행 | Setup → SHA-256 무결성 → 캐시 확인/15항목 CUDA 검증 → 4-job Canary → 100-job Dual-GPU DEV → `_COMPLETE.zip` 노출 & Drive 백업 |
| **`'VERIFY_ONLY'`** | 검증 전용 모드 (DEV 학습 미실행) | Setup → 무결성 → 15항목 CUDA 기계적·Phase A 검증 강제 재실행 + 4-job Canary → 검증 보고서 ZIP 저장 |
| **`'SMOKE'`** | 단축 12블록 통합 스모크 | Setup → 무결성 → 검증 → 12블록 스모크 실행 → 스모크 ZIP 검증·백업 |
| **`'RESUME'`** | 세션 타임아웃·중단 복구 | `/kaggle/input` 또는 Drive의 최신 `_PARTIAL.zip` 복원 → 완료(`RESULT_COMMITTED`) 생애 건너뛰기 → 불균등 진행 생애 체크포인트별 동적 배치 재개 |
| **`'EXPORT_PARTIAL'`** | 즉시 부분 백업 | 현재까지 완료 결과 + 전 세대 체크포인트 즉시 `_PARTIAL.zip` 패키징 및 백업 |

---

## 3. 무결성·충돌 방지·중단 안전장치
1. **완료 vs 부분 ZIP 엄격 구분**:
   - 전 작업 `100/100 RESULT_COMMITTED` 통과 시에만 `PM_OMEGA_V23_RKG002_GPU_DEV_<run_id>_COMPLETE.zip` 생성.
   - 중단·오류·미완료 시 `try/except/finally`가 자동으로 `PM_OMEGA_V23_RKG002_GPU_DEV_<run_id>_PARTIAL.zip`을 생성하고, ZIP이 아예 없을 경우 `[EXPLICIT WARNING]`을 명시 출력한다.
2. **불균등 체크포인트 재개 및 stage_probes 보존**:
   - 모든 세대 체크포인트(`ckpt_gen_000001.pt` 등 2세대 보관 + 단일 원자 `commit_pointer.json`)가 `stage_probes`, `stage3_entry_curve`, `event_counts`를 함께 저장한다.
   - 재개 시 완료 생애는 절대 재실행하지 않으며, 서로 다른 블록까지 진행된 생애들은 `completed_blocks`별로 자동 분리 배치되어 단 1블록도 유실하지 않는다.
3. **독립 실험 혼합 금지**:
   - 모든 결과는 `experiment_id`, `mode`, `run_id`, `runtime_identity`로 분리된 디렉터리에 기록되며, 기존 `omega_v23_rkg_neon` Run 1이나 `omega_mc0_v22_r6` 아카이브와 절대 혼합되지 않는다.
