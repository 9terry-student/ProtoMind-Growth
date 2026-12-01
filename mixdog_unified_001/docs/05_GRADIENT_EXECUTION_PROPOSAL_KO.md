# 05. 신규 Gradient 학습 경로 실행 제안서 (`G-MIXDOG-01`)

기준일: 2026-12-02 KST | 상태: **사용자 명시적 승인 대기 (`GRADIENT_EXECUTION_LOCK = True`)**

본 제안은 지시서 §15 및 연구 헌장 P01–P18에 따라 기존 연구(F014-N, F015-O)의 gradient 권한 및 잔여 예산을 승계하지 않고, NOUS-OPERA 신경 표현 경로에 대한 신규 승인을 요청하기 위한 독립 실행 제안서다.

## 1. 모델 및 수학적 학습 목적
- **대상 모듈**: `mixdog_unified_001/core/neural_jepa.py` (`GradientLockedNeuralJEPA`)
- **수학적 목적함수**:
  $$\mathcal{L}_{\text{OPERA-N}}(\phi) = \mathcal{L}_{\text{obs-ground}}(\phi) + \lambda_{\text{act}}\mathcal{L}_{\text{act-contrast}}(\phi) + \lambda_{\text{ctx}}\mathcal{L}_{\text{ctx-iVAE}}(\phi) + \lambda_{\text{tilt}}\mathcal{L}_{\text{op-tilt}}(\phi;\,\text{sg}(\mathcal{O})) + \lambda_{\text{reg}}\mathcal{L}_{\text{cov}}(\phi)$$
  - **고유벡터 역전파 완전 제거**: 기능 연산자 집합 $\mathcal{O}$는 stop-gradient(`sg`) 상태에서 예측 공간 가산 잔차 틸트로만 작용하므로 LCN-1의 $1/(\lambda_i-\lambda_0)$ 타 원천 억압(-0.21)을 구조적으로 배제한다.
  - **관측 기반 바닥**: EMA 자기-타깃 단독 붕괴(P4')를 방지하기 위해 다단계 관측 투영 $\Phi(o_{t+k})$ 예측 바닥을 포함한다.
  - **$y$-판독 엄격 격리**: 과제 $y$ 판독기 파라미터의 gradient는 공유 관측 인코더 $\phi$로 **절대 역전파되지 않는다**(F014-N Arm6 및 F015-O G1 $y$-지도 교란 원천 차단).

## 2. Gradient 소유권 및 전달 경로
| 파라미터 집단 | 소유 옵티마이저 | 허용 손실 항 | 금지 경로 |
|---|---|---|---|
| 공유 관측 인코더 $E_\phi$ | `opt_enc` (AdamW) | 관측 바닥 + 행동 대비 + 맥락 분산 변조 + `sg(O)` 틸트 | $y$-판독 손실, 고유벡터 미분, 평가기 잠재 변수 |
| 기능 연산자 은행 $\mathcal{O}$ | 비경사 닫힌형/스펙트럼 갱신 | 관측 탐침 적합 | 인코더와 결합 역전파 금지 |
| $y$-판독기 $h_\psi$ | `opt_readout` (독립, `z.detach()`) | 과제 예측 MSE | `E_phi`로의 gradient 전달 0 (매 250 step `autograd.grad` 검증) |

## 3. Core–평가기 정보 경계
- Core는 오직 관측-행동 시퀀스 `(O_t, A_t)`와 출생 후 held-out 관측 탐침만 수신한다.
- 평가기 잠재 원천(`s0..s3`), 참 법칙 매개변수, 보호 확인 시드(`SEED_REGISTRY.json`)는 Core에서 물리적·AST 수준으로 격리된다(`run_p0_boundary_check.py` 자동 검증).

## 4. 실험 가설 및 동등 예산 대조군
- **시드 범위**: `996001–996012` (12개 신규 독립 DEV 루트; 보호 시드 및 F014/F015 시드와 0 충돌).
- **비교 팔 (전부 동일 optimizer step 상한 및 동일 라벨 접근 조건)**:
  1. `OPERA-Neural-Full` (이중 부분공간 + `sg(O)` 가산 틸트 + 격리 $y$-판독)
  2. `OPERA-Neural-RandomOp` (무작위/오류 연산자 내용 통제 — 지식 내용 인과 기여 분리!)
  3. `Matched-Fresh-GRU` (동등 파라미터·스텝 직접 지도/자기지도 강기준선)
  4. `Passive-JEPA-Grounded` (연산자 틸트 제거 대조)
- **사전 등록 핵심 판정 기준**:
  - **G-H1 (비억압 공존)**: 타 원천(`s0/s2/s3`) 선형 탐침 $R^2$가 `Passive-JEPA-Grounded` 대비 비열등($\ge -0.03$, LCN-1의 $-0.21$ 해소).
  - **G-H2 (지식 내용 우위)**: 고정 장애 모수/tight-prior 미경험 표적 $y_2$ few-shot에서 `OPERA-Neural-Full`이 `OPERA-Neural-RandomOp`보다 유의하게 우수(95% t-CI < 0).
  - **G-H3 (Gradient 소유권 무결성)**: $y$-판독기에서 인코더로의 gradient 노름 = `0.0` (100% 측정 지점).

## 5. 스텝 상한, 계산 예산, 중단·복구 및 자원 충돌 방지
- **실행 환경**: 로컬 CPU 16코어 (`torch 2.12.1+cpu`, CUDA 없음).
- **스텝 상한**: 모델당 최대 `2,000` optimizer steps × 4팔 × 12루트 = 총 상한 `96,000` steps.
- **예상 계산 비용**: 약 **1.4–1.8 CPU-h** (승인 요청 상한: **2.5 CPU-h**, 선행 연구 예산과 완전 분리).
- **강제 중단 및 복구**: 루트 단위 원자적 JSON 체크포인트 저장, 작업자 수 $\le 4$ 제한(`workers * wall_cap < remaining_budget` 사전 확인), `CPU_GPU_LEDGER.jsonl`에 START/END/FAILED 전량 기록, 중단 시 완료 루트 건너뛰고 재개 가능.
- **자원 충돌 방지**: 기존 실행 프로세스 0개 확인 후 실행; 작업 디렉터리는 `C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo`로 완전 분리.

## 6. 승인 요청 범위
- **요청**: 위 `G-MIXDOG-01` 독립 DEV 신경 실행 (상한 2.5 CPU-h, 12 DEV 루트 `996001–996012`, 총 $\le 96,000$ steps).
- **미포함 (별도 승인 대상)**: 공식 확증, 보호 시드 실행, `main` 브랜치 병합, 공식 아키텍처 전환.
