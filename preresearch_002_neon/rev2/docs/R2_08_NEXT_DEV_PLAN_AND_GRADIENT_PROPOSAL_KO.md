# R2-08 — Next DEV Roadmap and Revised Section 12 Neural Gradient Learning Proposal

본 문서는 지시서 §12의 요구에 따라 **(1) Revision 1의 미승인 6-Arm 신경 `NOUS-QJEPA` 제안과 Revision 2의 이질적 자기성장 `NOUS-HFC` 신경 제안의 정확한 비교·수정안**을 제시하고, **(2) 다음 비기울기 및 승인 조건부 신경 DEV 실행 계획**을 등록한다.

- **Rev 1 제안 상태**: [GRADIENT_PROPOSAL_QJEPA_R1.json](../../rev1/registry/GRADIENT_PROPOSAL_QJEPA_R1.json) — **미승인·미실행 유지 (`optimizer.step = 0`)**
- **Rev 2 개정 제안 등록 파일**: [GRADIENT_PROPOSAL_HFC_R2.json](../registry/GRADIENT_PROPOSAL_HFC_R2.json) — **`PROPOSED_NOT_APPROVED_NOT_RUN` (`optimizer.step = 0`, 별도 사용자 승인 전 절대 실행 금지)**

---

## 1. Rev 1 6-Arm `QJEPA` 기울기 제안 vs Rev 2 7-Arm `HFC` 기울기 제안 비교

| 비교 항목 | Rev 1 제안 (`GRADIENT_PROPOSAL_QJEPA_R1.json`) | **Rev 2 개정 제안 (`GRADIENT_PROPOSAL_HFC_R2.json`) — 권고** |
|---|---|---|
| **검증 범위** | 단일 모놀리식 2섬유(`z^K + z^free`) 신경 `NOUS-QJEPA` 6개 팔 | **통합 7-Arm 직접 대결**: Rev 1 모놀리식 `NOUS-QJEPA`(Arm-4)와 **이질적 자기성장 `NOUS-HFC-Neural`(Arm-6)** 및 **동일 FLOPs Neural MoE(Arm-3)**, **Naive Neural FL(Arm-5)**을 **동일 세계·동일 예산**에서 직접 경쟁! |
| **핵심 해결 대상** | 비선형 감각 워핑 + 느린 방해자 억제 + 양방향 지식-표현 루프 | 위 전부 **+** **`R2-V1` 회전 사건-래치 병목 돌파** (미분 가능 소프트-게이트 $\sigma((v_g^\top z - \tau)/T)$ 어닐링) **+** 비선형 다생애 복귀 재활성 **+** 비선형 `E_repr` 표류 내성 |
| **기울기 경계 (Gradient Firewall)** | 단일 인코더 $E_\theta$ + 리만 전처리기 $M(\mathcal{K}, \mathcal{T})$ | **이중 방화벽**: (1) Tier-1 $E_{\text{shared}}$는 자체지도 Action-Causal + C-JEPA + 혁신 VISReg만 역전파; (2) **이질 세포 간 직접 기울기·가중치·잠재 평균 절대 금지**, 오직 detached FKP + 3단계 방벽 + `E_repr` 앵커 재정렬로만 연결! |
| **제안 예산** | `1.5 GPU-h` (또는 `4.0 CPU-h`), `<= 2,000 steps/seed` | **`2.0 GPU-h` (또는 `5.0 CPU-h`)**, 1 worker, `<= 2,000 steps/life`, 신규 충돌 검사 DEV 시드 |
| **과학적 효율성** | `NOUS-QJEPA`만 검증; `HFC` 우월성 여부 미판별 | **단 1회의 승인 실험으로 Rev 1 가설(H-G1~G3)과 Rev 2 가설(H-R2G1~G3)을 동시 판별!** 만약 `Arm-6`이 `Arm-4`를 못 이기면 `NOUS-HFC` 가설을 즉시 기각하고 `NOUS-QJEPA`로 복귀 가능 |

### 권고 결론
Rev 1의 6-Arm 계획을 단독 실행하는 것보다 **Rev 2의 통합 7-Arm 벤치마크(Arm-4에 Rev 1 `NOUS-QJEPA`를 정식 포함!)로 업그레이드 실행**하는 것이 정보량·공정성·반증 가능성 모든 면에서 엄밀히 우월하다.

---

## 2. Rev 2 통합 7-Arm 신경 DEV 설계 요약 (`PROPOSED_NOT_APPROVED_NOT_RUN`)

### 2.1 공정 비교 7개 팔 (동일 총경험, 활성 FLOPs 매칭, 평가기 라벨·보상 기울기 `0`)
- **Arm-0 (`Fresh-Neural-AR`)**: 원시 감각 순환 자기회귀 기준선.
- **Arm-1 (`Passive-Neural-JEPA-VISReg`)**: 행동 없는 수동 JEPA + VISReg (비선형 V6a 방해자 기준선).
- **Arm-2 (`Monolithic-Action-C-JEPA`)**: 지식 결정화·세포 성장 없는 단일 개조 JEPA.
- **Arm-3 (`Compute-Matched-Neural-MoE`)**: Arm-6과 활성 FLOPs를 일치시킨 고정 $K=4$ 신경 전문가 + 전역 top-2 라우터.
- **Arm-4 (`Rev1-NOUS-QJEPA-Neural`)**: Rev 1의 2섬유(`z^K + z^free`) 모놀리식 QJEPA.
- **Arm-5 (`Naive-Neural-FL`)**: 3단계 방벽 없는 `FedProto` / 무보정 `FedDF` 신경 연합.
- **Arm-6 (`NOUS-HFC-Neural-Full`)**: 2단 다중 공간 JEPA + 이질 개념세포(소프트-게이트 어닐링 사건-래치 포함) + 좌표 불변 FKP + 상각-MDL 자율 성장/재활성 + 6종 간선 분산 반증.

### 2.2 조기 중단 관문(Kill Gates) 및 엄격한 기각(Falsification) 기준
- **Kill Gates**:
  - `Gate-H0`: 500스텝 내 `Arm-6`이 `Arm-1` 대비 방해자 억제 $2\times$ 미달 시 중단.
  - `Gate-H1`: 오염 동료 채택률 $> 5\%$ 또는 무공통구조 거짓 통합률 $> 10\%$ 시 중단.
  - `Gate-H2`: 정지 레짐에서 공유 인코더 $E_{\text{shared}}$ 업데이트로 인한 세포 오분할 $> 20\%$ 시 중단.
  - `Gate-H3`: 예산 상한(`2.0 GPU-h` / `5.0 CPU-h`) 도달 시 무연장 종료.
- **성공 및 명시적 반증(Falsification) 기준**:
  - **`H-R2G1` (`R2-V1` 병목 돌파)**: 비선형 워핑 16D + 느린 방해자 + 곱셈 + 사건-래치 세계에서 `Arm-6`이 동일 FLOPs 기준 `Arm-4 (Rev1-QJEPA)` 대비 $\ge 20\%$, `Arm-3 (Fixed MoE)` 대비 $\ge 25\%$ 우세.
  - **`H-R2G2` (다생애 복귀 전이)**: 6생애 비정상·복귀 세계에서 `Arm-6` 복귀 재활성 $\ge 70\%$ 및 `Arm-3 / Arm-4` 대비 전향 NMSE $\ge 2\times$ 개선.
  - **`H-R2G3` (음성 대조 규율)**: 단순 균질 비선형 세계에서 `Arm-6`이 `Arm-2` 대비 `1.05×` 이내 비열등 유지(무분별 성장 금지).
  - **반증 조건**: 만약 `Arm-6`이 동일 FLOPs에서 `H-R2G1`과 `H-R2G2` **둘 다** `Arm-4 (Rev1-QJEPA)`를 이기지 못하면, **이질적 다중 세포 연합 가설을 기각하고 모놀리식 `NOUS-QJEPA`로 회귀한다!**

---

## 3. 단계별 차기 DEV 로드맵

1. **Stage A (비기울기 단기 보완 — 선택)**: 이종 감각(공통 탐침 부재) 간 스펙트럼 + 행동-응답 기하 정렬 전이 고도화 (`R1-V3` `0.912` 개선) 및 $M \ge 50$ 대규모 세포 풀 $O(M \log M)$ 공활성 인덱싱 프로토타입.
2. **Stage B (사용자 승인 후 §12 신경 기울기 7-Arm 검증 — 최우선 권장)**: [GRADIENT_PROPOSAL_HFC_R2.json](../registry/GRADIENT_PROPOSAL_HFC_R2.json) 실행으로 `R2-V1`의 비선형·회전 사건-래치 병목과 `NOUS-HFC` vs `NOUS-QJEPA` vs `Fixed-MoE`의 최종 신경 우열 확정.
3. **Stage C (R014+ 후보 통합 준비)**: Stage B 통과 시 Opus R013의 `FF` 평가 규격과 공동 설명 원리를 결합한 차세대 통합 Core 공식 제안.
