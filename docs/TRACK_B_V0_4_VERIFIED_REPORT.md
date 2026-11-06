# Origin v0.4 — 구현 및 검증 보고서

- **IMPLEMENTED** · `track_b_v04`에 원형과 Revision·Split·Merge·Retire의 계보, 실제 후보·점수·margin, 동결 재생·가중치 교차, Anchored와 Action-Effect, E4/E4-Negative, 순차 Hold, 연구자용 읽기 전용 조회를 구현했다.
- **TESTED** · 공식 v0.3 9개 산출물의 로컬 SHA-256과 Drive MD5·크기·부모를 대조했다. 원본 패키지 47개 파일은 Source ZIP에서 바이트 단위 일치. CPU 12/12, 30 passed 및 CUDA 6 skipped, E0 cycle 3 별도 프로세스 복원. Tesla T4×2 12/12, 같은 Kaggle 런타임의 독립 CPU shadow 12/12. GPU 실행 상태 `PASS`. 워커별 테스트 ['36/36', '36/36']. Kaggle 자동 업로드 `KAGGLE_SECRET_UNAVAILABLE`.
- **EXPERIMENTALLY SUPPORTED** · E4 정렬의 독립 예측 개선과 교란에 따른 행동·결과 차이. P17 경로 검산과 실제 개입을 별도로 기록.
- **PARTIALLY SUPPORTED** · Anchored 및 잠재 Action-Effect의 본체 변경 후 기능 유지, 순차 검증의 경험 절감. 각각 생존·지원 조건 및 미승인 유용 후보와 함께 판단한다.
- **REFUTED** · 현재 재검증만으로 E4-Negative 오인식을 제거한다는 가설. 높은 기계적 설명 충실도가 기능적 동일성까지 보장한다는 해석도 반례와 맞지 않는다.
- **UNVERIFIED** · 학습 전 기간 동결 arm, 다양한 센서 변환 가족·행동 ID 재배열·장기 기능의 일반화, 반복 검증 오판 확률 보장, 임의 환경의 보편적 구조 결정 재현성.
- **FAILED** · E4-Negative에서 CPU 원형 2/10 오인 승인, 독립 감사에도 1건 유지. T4×2도 2/10 오인 승인했고 독립 감사에서 두 건이 모두 탈락했다. 노트북 자동 업로드는 `KAGGLE_SECRET_UNAVAILABLE`였으며 결과는 인증된 Drive API로 별도 보존했다.

## 18개 질문의 측정 근거

| # | 측정 결과 | 원시 근거 |
|---:|---|---|
| 1 | 동결 계산의 최초 수치 차이는 인코더를 기준으로 추적했다. 공통 경험 12/12, 유형별 집계 9/12, 모든 승인 사건 3/12, ID 독립 계보 3/12. | `frozen_replay.json`, `comparison.json` |
| 2 | 가중치와 실행 장치 교차를 분리했다. 자연 학습 첫 구조 분기 {'admission_loss_or_support': 1, 'candidate_set': 8}. | `crossed_weights_device.json`, `trace.jsonl` |
| 3 | v0.3 유형별 집계 5/12 기준. 공통 경험 12/12, 유형별 집계 9/12, 모든 승인 사건 3/12, ID 독립 계보 3/12. | `comparison.json`, `v03_frozen_reproduction.json` |
| 4 | CPU 동결 경로 12개 합계 FP32 1.630초, FP64 1.636초. GPU 경로는 구조 안정성 보고서. | `frozen_replay.json` |
| 5 | Anchored 최초 세포의 현재 본체 손상 4/52, 잔차 19/30. | `concept_identity.json` |
| 6 | Action-Effect 기능 기준 47/50, 결합형 55/58. | `concept_identity.json` |
| 7 | Revision에서 같은 ID의 기능 차이 기준 초과 잔차 6건, Action-Effect 2건. 서로 다른 ID 중 일부는 지원이 겹치는 곳에서 유사. | `functional_identity_pairs.json` |
| 8 | E4 직접 .119991→정렬 .006328, 원형 재승인 및 독립 감사 10/10. | `alignment.json` |
| 9 | 초기 세포·정답 개념·사전 학습 가중치 0, 정렬 입력 숫자 경험만 사용. | `result.json`, 소스, 누출 차단 테스트 |
| 10 | E4-Negative 원형 오인 2/10, 독립 감사에서도 1건. | `alignment.json` |
| 11 | 정렬 제거 160/192, 교란 151/192에서 행동 변경. E4 세포 차단 시 실제 목표 오차 .002284→.002769. | `E4_plans_before_scoring.json`, `alignment.json` |
| 12 | 순차 검증 35.7% 절감, 승인 144→140, 거짓 승인 12→10. | `trace.jsonl`, `cpu_summary.json` |
| 13 | 유용 거절 54→40, 유용 보류 0→16. 유용 미승인 합계 54→56. | `decisions.json` |
| 14 | CPU Return MSE 비세포 .026211, 잔차 .025833, 고정 .025133, 결합 .023702, 무검증 .031044. | `result.json`, 개념 정체성 비용표 |
| 15 | CPU 출력 검산 192개에서 오차 0, 세포 제거 시 31/768 행동 선택 변경. | `causal_interventions.json`, `trace.jsonl` |
| 16 | CPU 12/12. Tesla T4×2 12/12, 같은 Kaggle 런타임의 독립 CPU shadow 12/12. GPU 실행 상태 `PASS`. 워커별 테스트 ['36/36', '36/36']. Kaggle 자동 업로드 `KAGGLE_SECRET_UNAVAILABLE`. | `cpu_tests.xml`, `gpu_execution_status.json`, worker 로그 |
| 17 | 센서 정렬의 예측 개선 지지, Negative 식별 규칙 반증, 노화·예산 가설 부분 지지. | 위 대조 실험 |
| 18 | Anchored/Action-Effect를 후속 비교군으로 유지. E4-Negative에서 원형 동일성 자동 승인과 고정 margin의 기본 채택 보류. | 독립 감사와 경계 비용 |

## 원시 증거

공식 Source SHA-256 `cb9b71eb2416eedad5b94420ed2851e7a349dc6425e15b5d3a69b5e51e61eeae`. v0.4 확인 프로토콜은 E2 파일럿과 별도이며 소스의 `track_b_v04/protocol.json`에 고정했다. 원시 CPU 로그 197,825,645 B, 무손실 gzip 33,796,841 B, 색인 837,459 B. 실행당 평균 체크포인트 1.48 MB, CPU peak RSS 302.5 MB, run 11.55초. 분포별·실행별 비용을 보존했다. 파라미터·환경 전이·평가·저장·메모리 비용을 각각 비교한다.

[Source ZIP](https://drive.google.com/file/d/1ShPrEruTRHZOur1h8KX2Kj8p8x4X1WbK/view?usp=drivesdk) · [Kaggle 노트북](https://drive.google.com/file/d/15S487m1tAU5b0dc7dRjxT2v5L_0Nak11/view?usp=drivesdk) · [CPU Results](https://drive.google.com/file/d/1LVRcbLQIqNOvJgX-rCQoRhy1TBS55fhD/view?usp=drivesdk) · [GPU Results](https://drive.google.com/file/d/19xEHC2L6qbnQArT99o06krvCWmosAHLO/view?usp=drivesdk)
