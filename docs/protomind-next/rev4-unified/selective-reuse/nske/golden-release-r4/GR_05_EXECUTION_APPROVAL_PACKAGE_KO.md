# 실행 승인 패키지와 비용 (GR-05)

2026-11-29 KST

- 세 실행은 **각각 별도 승인 문자열과 별도 결과 파일**을 가진다.
- 모두 관측 완료 DEV만 사용한다. 신규 환경 시드 0, optimizer.step 0이다.
- 비용은 추정치다. LEVEL 작업 1건의 실측 시간 기록이 없어, A3 benchmark(P128 기준 63.3 CPU초)로 추정했다.

| 순서 | 실행 | 노트북 | 승인 문자열 | 결과 파일 | CPU (추정) | 선행 조건 |
|---|---|---|---|---|---|---|
| 1 | SR-GOLDEN-1.1 golden replay | R006_SR_GOLDEN_1_1_REPLAY_KAGGLE_CPU.ipynb | `SR-GOLDEN-1 APPROVED` | GOLDEN_REPLAY_RESULT.json | < 1 h | 감사 |
| 2 | TAU-Z-1 CROSS (또는 PROXY) | R006_TAU_Z_1_KAGGLE_CPU.ipynb | `TAU-Z-1 CROSS APPROVED` / `TAU-Z-1 PROXY APPROVED` | TAU_Z_RESULT_<MODE>.json | 0.8–1.6 h / 수 분 | 감사 (golden과 독립) |
| 3 | R4-CONNECTION-1 Kaggle 층 | R006_R4_CONNECTION_1_KAGGLE_CPU.ipynb | `R4-CONNECTION-1 APPROVED` | R4_CONNECTION_RESULT.json | ~1 h | 2의 τ_z 권장 (없으면 연결 전용 값) |
| 4 | SR-PROSPECTIVE-DEV 64 환경 | (미작성: 1–3 통과 후 동결 패키지로 작성) | 별도 | 별도 | 상한 24 h | 1 QUALIFIED, 2 동결, 3 QUALIFIED, A frozen arm 산출물, 계약 동결 |

## 입력 (Kaggle Datasets, 사용자 보유)

| 입력 | SHA-256 | 필요한 실행 |
|---|---|---|
| R4-1 ZIP 또는 3 parts | 0c804b79… | 1, 2 CROSS, 3 |
| A3 결과 ZIP 또는 2 parts | 90bc4936… | 1 (보고용, 선택) |
| LEVEL 결과 ZIP 또는 2 parts | 93bb4fa8… | 2 PROXY |

## 실행 순서 권고

- **같은 세션 권장:** 1을 먼저 실행하고, 같은 Kaggle 세션에서 2와 3을 실행하는 것을 권한다(fingerprint 공유).
- **결과 분리:** 2와 3의 결과는 golden 자격과 섞지 않는다.
- **세션이 달라질 때:** 4는 1의 fingerprint에서만 실행한다. 세션이 바뀌면 시작 전에 golden 카나리 1건을 비트 일치로 확인해야 한다.

## 실패 시 처리

- **golden:** NUMERIC_ONLY와 FAIL은 HOLD다. 기준을 바꾸지 않고 원인을 진단한다.
- **TAU-Z:** HOLD이면 PROXY로 대체할 수 있다. 다만 별도 승인이 필요하고, 라벨을 TAU_Z_PROXY로 명기한다.
- **R4-CONNECTION:** HOLD이면 64 환경을 실행할 수 없다.
