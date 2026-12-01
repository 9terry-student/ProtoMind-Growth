# R1-09 — Formal Neural Gradient Proposal (Section 18) and Revision 1 Handoff

본 문서는 (1) 지시서 §18이 요구한 **신경망 기울기 학습 경로 공식 제안서**(`PROPOSED_NOT_APPROVED_NOT_RUN`, 실행된 기울기 단계 `0`)와 (2) Revision 1 전체 산출물·재현 명령·헌장 준수 점검표를 완결 인계한다.

---

## 1. §18 공식 제안: `NOUS-QJEPA` 신경 기울기 학습 경로 (`PROPOSED_NOT_APPROVED_NOT_RUN`)

- **등록 파일**: [GRADIENT_PROPOSAL_QJEPA_R1.json](../registry/GRADIENT_PROPOSAL_QJEPA_R1.json)
- **제안 ID**: `PR002_R1_GRADIENT_PROPOSAL_NOUS_QJEPA_001`
- **현재 상태**: **`PROPOSED_NOT_APPROVED_NOT_RUN`** (**실행된 `optimizer.step = 0`**, 사용자의 명시적 승인 없이 실행 금지)

### 1.1 왜 기울기 학습이 과학적으로 정당화되는가
Revision 1의 비기울기 스펙트럼 프로토타입(`R1-V1`~`R1-V6`)은 선형 혼합 세계에서 행동-인과 + C-JEPA 방해자 억제(`0.946 -> 0.155`), 주변화 `HSS-KSE-R1` 영오염(`0.0%`), 당김 몫공간 표류 내성(`1.69e-15`), 분포 무가정 자율 반증(`100%`)을 입증했다. 그러나 **비선형 감각 워핑(시각/촉각/비선형 좌표 변환)**과 **강한 곱셈 변조 결합($s_2 \cdot s_1$, 선형 자유 섬유 $R^2 = 0.159$)**은 닫힌 선형 해의 이론적 경계 밖에 있다. Category-A 인간 기저 은행을 완전히 제거하려면 미분 가능한 인코더 $E_\theta$와 게이팅 예측기 $\mathcal{P}_{\mathcal{K},\phi}$의 자체지도 기울기 학습이 필수적이다.

### 1.2 수학적 목적함수 및 신경 구조
- **단일 자체지도 에너지** (평가기 보상·라벨 기울기 `0`!):
  $$\mathcal{J}_{\text{QJEPA}}(\theta, \phi; \mathcal{K}, \mathcal{T}) = \mathcal{L}_{\text{pred}} + \lambda_{\text{mask}}\mathcal{L}_{\text{C-mask}} + \lambda_{\text{iso}}\mathcal{R}_{\text{cond-innov-VISReg}} + \lambda_{\text{law}}\mathcal{L}_{\text{inv}} + \lambda_{\text{ent}}\mathcal{R}_{\text{gate-sparse}}$$
- **인코더 $E_\theta$**: 무라벨 원시 관측 $o_t$와 직전 행동 $a_{t-1}$을 잠재 섬유 다발 $z_t = (z_t^{\mathcal{K}}, z_t^{\text{free}}) \in \mathbb{R}^{d_{\mathcal{K}} + d_{\text{free}}}$로 사상하는 소형 인과 순환/대각 SSM 하이브리드(초기 $d_{\text{free}} = 16$). **EMA/stop-grad 미사용** — 조건부 혁신 VISReg(분산 힌지 + 1D 랜덤 사영 Epps–Pulley / Sliced-Wasserstein)로 붕괴 차단 및 $O(d)$ 식별성 확보.
- **게이팅 예측기 $\mathcal{P}_{\mathcal{K},\phi}$**: $\hat{z}_{t+1} = F_{\mathcal{K}}(z_t^{\mathcal{K}}, a_t) + G_{\mathcal{K}}(z_t^{\mathcal{K}}, a_t) \odot P_\phi(z_t^{\text{free}}, a_t)$.

### 1.3 기울기 소유권, 선택적 가소성, 안정성 및 롤백
- **기울기 소유권**: 100% Core 내부 자체지도 예측·정규화 에너지에서만 역전파. 외부 평가기 지표·과제 라벨·채널 의미는 AST 정적 방화벽으로 완전 차단.
- **리만 선택적 가소성**: 인증 지식 섬유 파라미터는 신뢰도에 비례하는 전처리기 $M_t(\mathcal{K}, \mathcal{T}) = (I + \sum_c \tau_c H_c)^{-1}$로 부드럽게 보호하며, 4종 간선 e-과정 반증 시 영향 원뿔에 결합된 $z^{\text{free}}$만 선택적으로 해동한다.
- **좌표 표류 방어**: 개념 정체성은 원시 가중치가 아니라 고정 탐침 창의 `AnchorQuotientCluster`로 유지하며, 모든 결정화·분기 변경은 `HOLD` $\to$ 독립 전향 검증 통과 시에만 `PROMOTE`, 실패 시 원자적 `ROLLBACK`.

### 1.4 6개 비교 팔 (Comparison Arms)
- **Arm-0 (`Fresh-MLP`)**: 잠재 공간·지식 없는 원시 관측 자기회귀 기준선.
- **Arm-1 (`Passive-JEPA-VISReg`)**: 행동 없는 수동 JEPA + VISReg (비선형 세계 V6a 재발 검증).
- **Arm-2 (`Action-C-JEPA-NoKnowledge`)**: 행동-조건 + C-JEPA 마스킹 + 혁신 VISReg (QOL 결정화·HSS-KSE·반증 DAG 제거).
- **Arm-3 (`QOL-ClosedForm-Only`)**: Rev 1 비기울기 선형 QJEPA (비선형 감각 한계 대조).
- **Arm-4 (`NOUS-QJEPA-Full`)**: 전체 통합 신경 `NOUS-QJEPA`.
- **Arm-5 (`Ablations`)**: (a) C-mask 제거, (b) 조건부 혁신 VISReg 제거, (c) 보존 법칙 에너지 제거, (d) 반증 선택 해동 제거.

### 1.5 예산, 조기 중단 관문 및 검증·반증 기준
- **제안 예산**: 최대 `1.5 GPU-h` (또는 `4.0 CPU-h`), 시드당 최대 `2,000` gradient steps, 신규 비중첩 DEV 시드 대역(승인 후 충돌 검사).
- **조기 중단 관문**:
  - `Gate-G0`: 500 스텝 내 Arm-4가 Arm-1 대비 방해자 억제 $2\times$ 미달 시 즉시 중단.
  - `Gate-G1`: 학습된 신경 잠재 위 `HSS-KSE-R1` 영가설 FWER $> 2\alpha_0$ 시 즉시 중단.
  - `Gate-G2`: 예산 상한 도달 시 무연장 강제 종료.
- **성공 / 기각 기준**:
  - **H-G1 (비선형 혼합 회복)**: 비선형 워핑 + 느린 방해자($\rho=0.985$)에서 Arm-4 참 부분공간 $R^2 \ge 0.80$ (Arm-3 $<0.45$, Arm-1 $<0.30$).
  - **H-G2 (양방향 지식 $\to$ 표현 가속)**: 다생애 비선형 합성 세계($n \ge 16$ 루트)에서 Arm-4가 Arm-2(지식 없는 C-JEPA) 대비 표본 수렴 $\ge 25\%$ 가속 및 OOD NMSE $\ge 20\%$ 개선. **미달 시 섬유 다발 양방향 결합 가설 기각.**
  - **H-G3 (반증 복구)**: 비선형 레짐 반전 시 Arm-4가 Arm-2 대비 $\ge 2\times$ 빠르게 복구하고 무관 개념 보존. 정지 레짐에서 앵커 개념 오분할 $> 30\%$ 발생 시 행동 앵커 충분성 가설 기각.

---

## 2. Revision 1 거버넌스·비간섭 점검표

- [x] **Rev 0 완전 보존**: `preresearch_002_neon/docs/00..09`, `code/qol/`, `results/qol_*.json` 변경 `0`건 (`git diff` 검증).
- [x] **Opus R013 완전 비간섭**: `C:\Users\Home1\NOUS_R013` 읽기 전용 관찰만 수행, 파일·프로세스 무변경.
- [x] **공식 브랜치·Authority 무변경**: 독립 브랜치 `research/nous-jepa-architecture-preresearch-002-neon` 전용 작업.
- [x] **0 Gradient Execution**: `optimizer.step = 0` (`torch` 미임포트 AST 검증 통과).
- [x] **CPU 예산 준수**: `36.27 s` (`0.01007 CPU-h` / 상한 `2.0 CPU-h`), 단일 스레드 실행.
- [x] **시드 격리**: DEV 전용 `862001–862999`, 825개 파일 충돌 `0`건.
- [x] **P13 정직 보고**: Rev 0 오류 3건 전면 철회, 6대 구현 결함 공개, `R1-V1/V3/V6` 미확증 CI 전부 원형 보고.

---

## 3. 재현 명령 및 산출물 색인

```powershell
$env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
python C:\Users\Home1\NOUS_ARCHITECTURE_PRERESEARCH_002_NEON\repo\preresearch_002_neon\rev1\code\run_rev1_experiments.py
```

- **문서 (`rev1/docs/`)**: `R1_00` ~ `R1_09` (총 10편)
- **순수 Core 코드 (`rev1/code/qjepa/`)**: `spectral_jepa.py`, `marginal_hss.py`, `quotient_metric.py`, `valid_falsification.py`, `jepa_inquiry.py`, `__init__.py`
- **검증 스크립트 & 결과**: `rev1/code/run_rev1_experiments.py`, `rev1/results/rev1_dev_results.json`
- **레지스트리 (`rev1/registry/`)**: `SEED_ALLOCATION_PR002_R1.json`, `SEED_COLLISION_CHECK_PR002_R1.json`, `GRADIENT_PROPOSAL_QJEPA_R1.json`, `PR002_R1_EXECUTION_STATE.json`
- **무결성 체크섬**: `rev1/SHA256SUMS.txt`

---

## 4. 사용자 의사결정 요청 사항

1. **`NOUS-QJEPA` (후보 C) 통합 방향 채택 여부**: Rev 0 `NOUS-QOL`을 대체하는 차세대 통합 아키텍처 후보로 확정할지 여부.
2. **차기 DEV 착수 승인**:
   - **옵션 1 (비기울기 `Next-DEV-A` 우선)**: 인간 단축 없는 범용 분해(`GenFQ`) 및 $D=64$ 고차원 검증을 먼저 강화.
   - **옵션 2 (§18 신경 기울기 `Next-DEV-B` 승인)**: [GRADIENT_PROPOSAL_QJEPA_R1.json](../registry/GRADIENT_PROPOSAL_QJEPA_R1.json)에 따른 1.5 GPU-h / 4 CPU-h 상한 소규모 신경 `NOUS-QJEPA` 6-Arm 검증 승인.
   - **옵션 3 (병행/단계적)**: `Next-DEV-A` 완료 후 `Next-DEV-B` 착수.
