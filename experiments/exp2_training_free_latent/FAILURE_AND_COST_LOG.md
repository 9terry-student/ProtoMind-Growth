# EXP2 FAILURE_AND_COST_LOG

| ID | 날짜(UTC) | 사건 | 비용 | 처리 |
|---|---|---|---|---|
| F-001 | 2026-12-18 07:10 | 로컬 단위 테스트용 transformers 5.20.2를 `--no-deps`로 설치해 `httpx2` 누락 import 오류 발생 | CPU 1분 | 의존성 포함 재설치(scratch target). 실험 결과와 무관 |
| F-002 | 2026-12-18 07:37 | 독립 리뷰에서 엔진 결함 8건 발견(DESIGN_LOG 07:40) | Stage 1 smoke(T4×2, 약 14분 wall = 0.47 GPU-h)가 수정 전 엔진으로 실행됨 | Stage 1은 smoke 전용으로 격하. 수정 후 테스트 46개 통과, Stage 2부터 수정된 엔진 사용 |
| F-004 | 2026-12-18 07:56 | B4i 설계 결함(리뷰 3차): `_same` 변형이 source=l−1이라 closed loop가 아니었고(base token의 layer l−1 출력을 open-loop로 주입), 진단값이 주입 residual 대신 고정 base token을 측정. 수정 전 코드로 `exp2-stage2b-inject` v1을 올렸지만 실제 모델 테스트 게이트에서 다른 이유(아래 F-005)로 멈춤 | 약 3분 세션(T4×2) ≈ 0.1 GPU-h | source ≥ layer를 assert로 강제, `_same`=source l, 진단은 주입 residual 사용. v1 결과 없음 |
| F-005 | 2026-12-18 08:02 | 실제 모델(GPU)에서 Inject(2,'pre') batch/single 결과가 5 closed-loop step 후 최대 0.19 차이(post norm 약 130의 약 0.15%)로 절대 허용오차 2e-3을 넘음. tiny CPU 모델에서는 1e-5 이내. v1, v2(`57ebeb8`) 모두 게이트에서 정지 | 2 세션 × 약 3분 ≈ 0.2 GPU-h | 1 step은 엄격 비교, 5 step은 상대오차 < 1e-2로 테스트를 분리(`474ee2c`). 해석: padding 배치의 fp32 rounding이 높은-norm residual loop에서 증폭됨. 모든 조건이 같은 batching을 쓰므로 paired 비교는 유효하지만, 같은 입력이라도 batch 구성에 따라 드물게 답이 달라질 수 있음 |
| F-006 | 2026-12-18 08:26 | Stage 2c(`exp2-stage2c-linsoft`)가 실제 모델 테스트 게이트에서 CUDA OOM으로 실패. 교차공분산 계산이 embedding 행렬 전체를 float64로 두 번 복사(2.3 GiB×2)했고, 앞선 테스트들이 13.4 GiB를 점유 중이었음 | 약 3분 세션(T4×2) ≈ 0.1 GPU-h | 행을 나눠 float64로 누적, 테스트 기준값도 나눠 계산, 테스트마다 gc 실행(`b593f5f`). 2c 조건은 Stage 2R에 포함해 다시 실행 |
| F-007 | 2026-12-18 08:28 | **측정 결함**: 제약 없는 readout(`Answer:` 뒤 greedy 6 token)에서 K=0이 형식 문제로 dev 300/300 파싱 실패(빈 think 뒤 모델이 설명부터 시작). K>0 이득을 부풀리는 혼입 | 실행 중인 Stage 2(약 4.4 GPU-h)와 완료된 Stage 2b v3(약 1.5 GPU-h)의 latent 조건 결과가 선택 근거로 쓸 수 없게 됨 | 주 readout을 숫자 제약 decoding으로 개정(`061a933`), 제약 없는 readout은 `pred_free`로 병기. 선택용 dev 재실행 Stage 2R(83개 조건, 약 3.4 GPU-h 예상). 기존 결과는 탐색 자료로 보존 |
| F-008 | 2026-12-18 10:55 | Stage 2(`exp2-stage2-screen`, 제약 없는 readout, 탐색 전용) GPU 그룹 0이 첫 조건 `A2_cot_think`(K=1536, batch 16, fp32)에서 CUDA OOM(14.44 GiB 사용 중 184 MiB 할당 실패). 그룹 0의 39개 조건 결과 없음, 그룹 1의 49개 조건은 완료 | 세션 약 2.4 h(T4×2) | Stage 3부터 A2 batch 8, launcher에 expandable_segments. 이 run은 F-007로 이미 탐색 자료였으므로 선택에 영향 없음. 그룹 1 결과(D_*, G_* 포함)는 탐색 자료로 보존 |
| C-001 | 2026-12-18 12:47 | Stage 2R(`exp2-stage2r-screen`) 정상 완료: 실제 모델 테스트 20개 통과, return code [0, 0], 83개 조건 | 세션 1.79 h(T4×2) | 선택에 사용 |
| F-003 | 2026-12-18 07:30 | `B6_soft_T1`과 `B7_soft_top8`이 모든 K에서 정확도가 같아 구현 결함을 의심 | 분석 CPU 수 초 | 진단 결과 혼합 분포가 사실상 one-hot(유효 token 수 1.0~1.7)이라 생긴 정상 현상. 결함 아님 |
