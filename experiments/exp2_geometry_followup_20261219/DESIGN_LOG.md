# EXP2-GP1 DESIGN_LOG

기존 EXP2 판정(`exp2_training_free_latent`, commit `094e08d`)과 별개의 탐색 파일럿이다. 권위 문서: `pilot/PREREG_KO.md`(본문·부록 A–C), 모설계 `FOLLOWUP_DESIGN_KO.md`, 사후 관찰 `FOLLOWUP_ANALYSIS_KO.md`.

| 시각(UTC) | 결정 | 근거 |
|---|---|---|
| 2026-12-19 오전 | F1-C는 신규 가설 검정에서 제외한 사후 재분석(`pilot/collapse.py` → `analysis/f1c.json`) | EXP2 원자료에 벡터 bank가 없음. 원벡터가 필요한 지표는 미측정으로 기록 |
| 2026-12-19 | GPU 제출 전 단일 호스트 SQLite 원장(`pilot/ledger.py`)과 장애 테스트 | 이전 EXP2 F-009/F-010(중복 실행·예산 초과) 재발 방지 |
| 2026-12-19 | 공급자 게이트가 막힌 동안 비용 없는 로컬 CPU 16문항 축소 탐색(`gp1_cpu`) | 사전등록 §자원. CPU 관찰은 T4 실측으로 환산하지 않음 |
| 2026-12-19 | F1 핵심은 동일 최종 길이 E/F/G(α=.25만 사전 고정). H는 부호 대조, raw는 길이 대조 | 사용자 지시(E/F/G 핵심, norm 통제) |
| 2026-12-19 | F2-B/C/D는 추가 2회로 고정, PL₂·NR₂ 대비 | 사용자 지시(제한적 후보, calibration에서만 선택) |
| 2026-12-19 17:00 | CPU 감사 지적 6건 반영(자식 프로세스 마감 타이머, 전 arm 기하 중단 규칙을 각도로 비교, 원자적 기록, 비용 계수 보완 등) | 독립 감사 `gp1-audit` |
| 2026-12-19 17:55 | 부록 A: GPU 실행을 CPU 결과 열람 전에 고정. N은 timing의 시간 필드만으로 계산 | 결과 기반 조건 변경 방지 |
| 2026-12-19 22:15 | 부록 B: RUNNING 미관측 시 예약 전액 과금, 초과는 Kaggle 로그 시계로 판정 | timing attempt 3 감시 공백(G-005) |
| 2026-12-19 22:30 | 세션 예약을 lane 전체가 아닌 N.json 소요로 산정, HALTED 종결, 보류 사실을 원장 `holds` 표에 영구 기록 | GPU 감사 `gp1-gpu-audit` 지적 #2·#3·#5·#6 및 보류 해제 중단 결함 |
| 2026-12-19 22:48 | 부록 C: donor bank를 float32 바이트로 적재하고 스크립트 크기 상한 검사. v1 F1·F2 protocol은 실행 없이 보존 후 재동결 | F1 attempt 4 push 400(G-007), CPU 크기 대조 |
