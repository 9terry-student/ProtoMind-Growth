# EXP2 FAILURE_AND_COST_LOG

| ID | 날짜(UTC) | 사건 | 비용 | 처리 |
|---|---|---|---|---|
| F-001 | 2026-12-18 07:10 | 로컬 단위 테스트용 transformers 5.20.2를 `--no-deps`로 설치해 `httpx2` 누락 import 오류 발생 | CPU 1분 | 의존성 포함 재설치(scratch target). 실험 결과와 무관 |
| F-002 | 2026-12-18 07:37 | 독립 리뷰에서 엔진 결함 8건 발견(DESIGN_LOG 07:40) | Stage 1 smoke(T4×2, 약 14분 wall = 0.47 GPU-h)가 수정 전 엔진으로 실행됨 | Stage 1은 smoke 전용으로 격하. 수정 후 테스트 46개 통과, Stage 2부터 수정된 엔진 사용 |
| F-003 | 2026-12-18 07:30 | `B6_soft_T1`과 `B7_soft_top8`이 모든 K에서 정확도가 같아 구현 결함을 의심 | 분석 CPU 수 초 | 진단 결과 혼합 분포가 사실상 one-hot(유효 token 수 1.0~1.7)이라 생긴 정상 현상. 결함 아님 |
