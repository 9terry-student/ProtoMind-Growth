# OMEGA v2.4-SKD Kaggle Tesla T4×2 GPU 실행 및 복구 가이드

- 노트북 파일: `PM_OMEGA_V24_SKD001_GPU_DEV.ipynb` (코드 셀 5개, 마크다운 셀 0개, 자급자족형 소스/계약 내장)
- 현재 검증 상태: **정적 감사 + CPU `VERIFY_ONLY` 건조시험 통과**, **CUDA / Kaggle GPU 실제 실행은 `NOT_EXECUTED`**

## 1. 실행 모드 (`OMEGA_V24_EXECUTION_MODE`)

| 모드 | 용도 | 실행 범위 | 출력 ZIP 접미사 |
|---|---|---|---|
| **`GPU_DEV` (기본값)** | 확장 8-root DEV 본실험 (`71001..71008`) | 10항목 기계 검증 + S1/S2 전 작업 (2×T4 분산) | `_COMPLETE.zip` (중단 시 `_PARTIAL.zip`) |
| `VERIFY_ONLY` | 빠른 무결성·건조 검증 | 10항목 기계 검증 + E2/E7 최소 3작업 | `_COMPLETE.zip` |
| `SMOKE` | 2-root 소규모 GPU 확인 | 10항목 기계 검증 + E1/E2/E5/E7 2-root | `_COMPLETE.zip` |
| `RESUME` | 중단된 동일 소스·동일 `RUN_ID` 재개 | **소스·계약·런타임 SHA-256 완전 일치 시에만** 완료 JSON 재사용 | `_COMPLETE.zip` / `_PARTIAL.zip` |
| `EXPORT_PARTIAL` | 중단 후 현재까지 완료된 작업만 강제 패키징 | 신규 학습 없음 | `_PARTIAL.zip` |

## 2. 잠금 확증 집합 보호 및 중단 복구
1. `62001..62012`, `72001..72012`, `compositional_probe_B_confirm`, `action_disambig_confirm`은 코드 레벨 `assert`로 차단되어 있다.
2. 소스 또는 계약이 변경되면 기존 JSON은 자동 재사용되지 않는다(**Fail-Closed**).
3. 출력 파일(검증 리포트, 요약 JSON, ZIP) 중 하나라도 생성되지 않거나 크기가 0이면 Cell 5가 `[CRITICAL WARNING]`과 함께 즉시 예외를 발생시킨다.
4. Kaggle Drive 자동 업로드를 사용할 경우 `OMEGA_V24_UPLOAD_DRIVE=1` 및 Kaggle Secret `RCLONE_CONF_B64`를 사용한다(소스·노트북 내 비밀키/토큰 0건).
