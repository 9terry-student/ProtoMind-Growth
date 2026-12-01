# F014-N-02 — Amended Section 8 Gradient Plan, Independent Hypotheses A–F, and Approval Handoff

본 문서는 **FOUNDATION-014 Track N**의 개정 기울기 등록부([GRADIENT_PROPOSAL_F014_TRACK_N.json](../registry/GRADIENT_PROPOSAL_F014_TRACK_N.json)) 요약과 사용자 실행 승인 요청을 정리한다.

---

## 1. 기존 `GRADIENT_PROPOSAL_HFC_R2.json` 대비 변경 사항 (개정 등록 사유)

1. **LCN 지식 $\to$ 표현 기울기 요청 추가**: 인증 `LIVE` 세포가 Tier-1 신경 JEPA 인코더 $E_\theta$로 국소 가능도 요청 $\nabla_z \ell_{C_k}(z)$을 역전파하여 비선형 감각 속 수동 원인을 식별하도록 통합.
2. **LCN 사전/증거 분리 방화벽**: 빌려온 FEM과 $\phi$-템플릿은 `BORROWED_PRIOR`로만 투입(증거 가중치 `0`), 이질 세포 간 직접 가중치/잠재 평균 기울기 경로 완전 금지.
3. **비선형·지속 상태 대조군 상향(§6 공정성)**: Fresh, Passive-JEPA, Action-C-JEPA, Compute-Matched MoE, QJEPA 전원에 GRU+MLP 지속 비선형성 부여 + Exp B의 노이즈 잠재 부모 라벨 완전 제거(순수 무라벨 8D 뷰 + 행동 부모 학습).
4. **하드웨어 실측 반영**: 로컬 환경이 `PyTorch 2.12.1+cpu` (CUDA 미탑재)임을 확인하고, `C0` 실측 프로브 기반으로 `<= 5.0 CPU-h` 예산 내 2단계 실행 계획을 정밀 보정.

---

## 2. 독립 6대 실증 가설(A–F) 및 독립 판정 원칙 (§5 & §8)

한 관문(예: Exp D 단일 생애)이 실패하더라도 독립된 다른 가설(예: Exp B 무라벨 협력, Exp E 보상 오염 검출, Exp F 개방형 복귀)을 함께 폐기하지 않고 **가설별 독립 판정**을 수행한다.

| 가설 | 검증 대상 | 핵심 대조 & 기록 지표 |
|---|---|---|
| **Exp A** | 학습된 비선형 JEPA 표현에서 전문 학습세포 자율 형성 여부 | `compositional_full` vs `homogeneous_nonlinear` (음성 대조) 세포 승격률 & 잔차 구조 설명력 |
| **Exp B** | 무라벨 8D 이종 뷰 부모 협력 $\to$ 단독 불가 창발 기능(`NeuralCompositeSpecialist`) 형성 | 에피소드 단위 `FF` vs Fresh-GRU 16D & 고립 8D 뷰; **부모 사전학습 FLOPs 별도 기록** |
| **Exp C** | 기존 지식 내용(세포 요청 + $\phi$-템플릿)의 신규 JEPA 표현·후속 학습 기여 | `know` vs `fresh` vs `rand_knowledge` (수동 원인 $R^2$ + `FF` 전향 부호) |
| **Exp D** | 동일 FLOPs·파라미터 예산에서 동적 세포(`Arm-6`) vs 7-Arm(`Arm-0..5`) | 훈련 FLOPs + 탐색/생성 FLOPs + 활성 추론 FLOPs + 메모리 + 통신 바이트 전수 대조 |
| **Exp E** | **보상된 오염(Compensated Poisoning)** & 공유 인코더 표류(`E_repr`) | **사용률 / 반사실 전향 신용 / 평가기 구조적 참** 3지표 분리 보고 + 6종 간선·R1–R6 국소 수정 |
| **Exp F** | 8생애 개방형(확장 구조·맥락 분화·복귀) vs 고정 세계 포화 | 부모·생성·탐색 비용 **모두 차감한 순(net) 누적 학습 효율** 추이 |

---

## 3. 거버넌스 감사 및 승인 후 실행 명령

- **보존 무결성**: PR002(`Rev 0/1/2`), PR003(`NOUS-LCN`), R013(`ca06284e`) 파일 무변경 확인.
- **실행된 기울기 단계**: **`0`** (`run_f014_track_n_neural.py`는 `--approve-gradient-execution` 플래그 없이는 `PermissionError`로 즉시 종료).
- **승인 후 즉시 실행 가능한 명령 (2단계)**:
  ```powershell
  # Stage 1 (예측 ~0.35 CPU-h, 상한 1.5 CPU-h): 핵심 4-Arm + Exp A/D/E + 음성 대조
  $env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
  python C:\Users\Home1\NOUS_F014_TRACK_N\repo\f014_track_n\code\scripts\run_f014_track_n_neural.py --stage stage1 --approve-gradient-execution --n-roots 8 --cpu-cap-h 1.5

  # Stage 2 (예측 ~0.88 CPU-h, 상한 3.5 CPU-h): 전체 7-Arm + Exp B/C/F
  python C:\Users\Home1\NOUS_F014_TRACK_N\repo\f014_track_n\code\scripts\run_f014_track_n_neural.py --stage stage2 --approve-gradient-execution --n-roots 8 --cpu-cap-h 3.5
  ```

### 사용자 승인 요청
아래 중 원하시는 실행 권한 범위를 지시해 주십시오:
- **옵션 1 (권장 — Stage 1 우선 승인, 상한 `1.5 CPU-h`)**: 핵심 4-Arm(`Fresh-GRU`, `Action-C-JEPA`, `Compute-Matched Neural MoE`, `NOUS-HFC-N`) + Exp A/D/E + 음성 대조를 먼저 실행(`~21분`)해 실제 신경 학습 신호를 확인한 뒤 Stage 2 진행.
- **옵션 2 (Stage 1 + Stage 2 일괄 승인, 총 상한 `5.0 CPU-h`)**: 전체 7-Arm 및 Exp A–F를 예측 `~1.23 CPU-h` 범위에서 순차 완주.
- **옵션 3 (실행 전 설계 수정 요청)**: 특정 Arm·세계 조건·실험 지표 조정 후 실행.
