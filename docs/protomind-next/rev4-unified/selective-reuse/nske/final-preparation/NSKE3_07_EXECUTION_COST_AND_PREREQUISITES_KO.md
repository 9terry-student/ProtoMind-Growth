# Research 006 — NSKE 최종 준비: 실제 실행 비용 및 준비물

2026-11-29 KST · 견적이며 과금 작업은 제출하지 않았다.

## 1. 단계별 비용

| 단계 | 승인 상태 | 경험(물리 전이) | CPU | 저장 | 비고 |
|---|---|---:|---:|---:|---|
| SR-GOLDEN-1 golden replay | 미승인 | 0 (관측 DEV 재계산) | < 1 CPU시간 (12 run × ~70초 + 1.05 GB 해시) | ~0.5 GB | Kaggle CPU 1 세션 |
| τ_z 동결 계산 | 미승인 (golden과 함께) | 0 | < 0.1 CPU시간 | 작음 | SR_DEV_ARRAYS.npz 필요 |
| R4_CONNECTION_QUALIFICATION | 코드 미작성 | 0 (관측 DEV prefix) | < 1 CPU시간 | 작음 | 실행기 v2 + R4 adapter |
| SR-PROSPECTIVE-DEV 64 환경 | 미승인 | 2,039,808 (상한, NSKE_08) | 상한 24 CPU시간 | 상한 32 GiB | ĝ_PL·뷰 우선 credit의 추가 비용은 무시 가능(< 1%) |
| SR-REPLICATE-ABS (선택) | 초안 | +98,304 (R1, 64 환경 규모일 때) | +0.5 CPU시간 (R2 사후) | 작음 | 별도 환경 집합 |

- **단가:** 가정 단가 USD 0.05–0.20/CPU시간이면 전향 DEV 상한 24시간 기준 USD 1.2–4.8이다. golden replay는 USD 0.2 미만이다. 제공자 견적이 아니다.

## 2. 준비물 체크리스트

| ID | 항목 | 상태 | 위치·해시 |
|---|---|---|---|
| R1 | R4-1 ZIP 또는 3 parts | 기존 Kaggle Dataset (사용자 보유) | 0c804b79… |
| R2 | A3 결과 ZIP (보고용 비교) | 기존 Kaggle Dataset | 90bc4936… |
| R3 | golden 실행 노트북과 패키지 | **준비 완료** | `R006_SR_GOLDEN_1_REPLAY_KAGGLE_CPU.ipynb` (ae9bd85f…), 패키지 ddcd8230… |
| R4 | SR_DEV_ARRAYS.npz (τ_z 산출용) | Drive에 있음. 이번 세션에서 staging 불가(깊이 8, 10 MB 초과) | sha d9306091… (SR 매니페스트) |
| R5 | τ_z 산출 스크립트 | 정의만 있음(NSKE3_02 §3). 코드는 R4 확보 후 작성·동결 | — |
| R6 | 실행기 v2 + NSKE-3 | **준비 완료** (합성 23/23) | NSKE3_10 ZIP |
| R7 | R4 세계 adapter | **미작성** | — |
| R8 | 시드 namespace `SRPD` 규칙 | 규칙만 있음. 생성 0 | FM-C2 06 |
| R9 | ChatGPT 최종 계약 감사 | 대기 | NSKE3_09 |
| R10 | 사용자 승인 (golden / R4 연결 시험 / 전향 DEV를 각각) | 대기 | — |

## 3. 실행 순서 (각 단계는 이전 단계 통과와 별도 승인이 필요)

1. ChatGPT가 NSKE3 패키지를 감사한다.
2. 사용자가 SR-GOLDEN-1을 승인한다. Kaggle CPU에서 실행하고, τ_z도 같은 세션에서 산출해 동결한다.
3. SINGLE_RUNTIME_QUALIFIED를 받으면 R4 adapter를 작성하고 감사한 뒤 R4_CONNECTION_QUALIFICATION을 실행한다(관측 DEV prefix만 사용).
4. SR-PROSPECTIVE-DEV 계약을 동결하고(해시 기록) 사용자가 승인한다.
5. 그 뒤에야 64 환경을 실행한다. 신규 시드 생성은 이 단계에서 처음 일어난다.
