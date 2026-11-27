# OMEGA v2.5-RKI Kaggle Tesla T4×2 Dual-GPU 실행 및 복구 가이드

- 노트북: `PM_OMEGA_V25_RKI001_GPU_DEV.ipynb` (코드 셀 5개, 마크다운 셀 0개, 자급자족형 소스/계약 내장)
- 현재 상태: **정적 감사 + CPU `VERIFY_ONLY` 건조시험 통과**, **CUDA 검증 및 Kaggle GPU 본실행은 `NOT_EXECUTED`**

## 1. 실행 모드 (`OMEGA_V25_EXECUTION_MODE`)
- `GPU_DEV` (기본값): Dual-GPU(`cuda:0`, `cuda:1`) 병렬 분산 실행, 8-root DEV(`81001..81008`), 전체 성능 벤치마크 미포함.
- `VERIFY_ONLY`: 11항목 기계·기능불변·인과 검증 + V2/E7 최소 3작업 건조 검증.
- `SMOKE`: 2-root(`81001, 81002`) 소규모 GPU 확인.
- `RESUME`: **동일 소스·계약·런타임 SHA-256 완전 일치 시에만** 완료 작업 JSON 재사용(중복 실행 방지).
- `EXPORT_PARTIAL`: 중단 시점까지 완료된 작업만 `_PARTIAL.zip`으로 강제 패키징.

## 2. 안전·무결성 보증
1. 잠금 확증 집합(`62001..62012`, `72001..72012`, `82001..82012`, `V2_chain_confirm`, `E7_disambig_confirm`) 코드 레벨 차단.
2. `_COMPLETE.zip` vs `_PARTIAL.zip` 엄격 구분 및 `/kaggle/working` 노출; 미생성 또는 0바이트 시 즉시 `[CRITICAL ERROR]` 예외 발생.
3. Drive 업로드는 `OMEGA_V25_UPLOAD_DRIVE=1` + Kaggle Secret `RCLONE_CONF_B64` 사용(소스·노트북 내 비밀키 0건).
