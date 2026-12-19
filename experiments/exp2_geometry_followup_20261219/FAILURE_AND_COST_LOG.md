# EXP2-GP1 FAILURE_AND_COST_LOG

예산: 무료 Kaggle T4, timing 1,800 / F1 6,300 / F2 6,300 device-s(합계 14,400 = 4 GPU-h, T4×2는 wall의 2배 계상). CPU lane은 로컬 3,600초. 원장: `C:\Users\Home1\EXP2_TRAINING_FREE_LATENT\gp1.sqlite3`.

| ID | 날짜(UTC) | 사건 | 비용(원장 과금 / 실제) | 처리 |
|---|---|---|---|---|
| G-001 | 2026-12-19 12:21 | Kaggle CPU timeout probe(`gp1-timeout-probe-cpu`, `-t 120`) | GPU 0 | 130–140초에 `CANCEL_ACKNOWLEDGED`, 출력 보존 확인 |
| G-002 | 2026-12-19 12:24 | 공급자 감사 agent 2개가 외부 모델 사용량 한도로 중단 | 0 | 다른 경로의 감사 agent로 대체 |
| G-003 | 2026-12-19 17:16 | T4×2 timeout probe(`gp1-timeout-probe-gpu`, attempt 1) | 332 device-s / 실행 약 136초×2 | 130–135초 사이 종료, 출력 보존 |
| G-004 | 2026-12-19 17:22 | CPU 축소 파일럿 run `d12cd82e…`(attempt 2), 56 arm 완료 | CPU 1,672초 / 같음 | 정상 |
| G-005 | 2026-12-19 18:21 | timing attempt 3: 상태 조회가 약 30분간 `Permission 'kernels.get' was denied`(rc=1)로 실패해 RUNNING 미관측. 구현 규칙상 1,818초를 상한으로 써서 OVERRUN 보류 | 1,468 device-s(예약 전액) / Kaggle 로그 142.6초, 내부 137.3초 | 실제 초과 증거 없음(로그·내부 기록·계정 쿼터). PREREG 부록 B로 미관측 시 예약 전액 과금 규칙을 정하고 정산. 원래 보류 기록 `gp1_gpu/timing/attempt_3_OVERRUN.json` 보존 |
| G-006 | 2026-12-19 22:26 | GPU 실행기 감사: 감시 공백 시 해제 불가, lane 전체 예약, HALTED 영구 차단, 정산 직후 중단 시 기록 유실, 보류 해제 중단 시 과소과금 | 0 | 동결 전 모두 수정, 재감사 통과 |
| G-007 | 2026-12-19 22:39 | F1 attempt 4 push가 `400 Bad Request (SaveKernel)`로 거절. 스크립트 1,254,114 bytes(donor bank 벡터를 JSON 숫자로 적재) | 1,716 device-s(UNKNOWN 규칙상 예약 전액) / GPU 0 | 무료 CPU 대조로 크기 한계(899,970 접수, 1,254,076 거절) 확인. bank를 float32 바이트로 적재, 크기 상한 검사 추가, v1 F1·F2 protocol은 실행 없이 보존 후 재동결(부록 C) |
| G-008 | 2026-12-19 22:40 | 크기 대조 CPU 커널 2개(`gp1-size-probe-big/mid`) | GPU 0 | `gp1_provider_probe/size_probe.json` |
