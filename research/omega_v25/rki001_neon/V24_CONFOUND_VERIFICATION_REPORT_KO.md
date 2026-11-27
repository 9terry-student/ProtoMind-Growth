# Phase A — OMEGA v2.4 교란 요인 직접 인과 검증 및 코드 감사 보고서

- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 검증 스크립트 및 원시 결과: `forensic/audit_v24_confounds.py`, `forensic/v24_phase_a_confound_audit.json` (소요 79.39s, v2.4 원본 소스 무수정 읽기 전용)
- 검증 대상: `E2_compositional_reemerge` 48블록 학습 완료된 동일 v2.4 `SKD_Unified` 상태 (`DEV roots 71001..71004`, 동일 프로브 궤적, 동일 최적화 파라미터 집합)

---

## 1. Phase A1 — `Frozen-Parent Cancellation Confound` 직접 2×2+Sham 분해 결과

| 조건 (동일 학습 상태 · 동일 프로브 궤적 · 동일 Adam 파라미터) | 초기 `b0` NLL | Same-Mode Eval AUC ↓ | Med-OFF Eval AUC ↓ |
|---|---:|---:|---:|
| `1_ParentON_MedON` (v2.4 Normal) | `2.9163` | `-0.3736` | `-0.0016` |
| `2_ParentON_MedOFF` (v2.4 Blocked) | `2.9163` | `-0.2712` | `-0.2712` |
| **`3_ParentOFF_MedON` (부모 강제 출력 제거 + 매개 유지)** | **`2.8093`** | **`-0.4303`** | `-0.3761` |
| `4_ParentOFF_MedOFF` (순수 무매개 기준선) | `2.8093` | `-0.4061` | `-0.4061` |
| `5_ParentOFF_MedShamPerStep` (v2.4 스텝별 노름 Sham) | `2.8093` | `-0.3917` | `-0.4054` |
| `6_ParentOFF_MedShamConstNorm` (상수-RMS 노름 Sham) | `2.8093` | `-0.3937` | `-0.4002` |
| `7_ParentON_MedShamPerStep` (v2.4 Sham) | `2.9163` | `-0.2504` | `-0.2516` |

### 정량적 인과 판정 (4/4 DEV Roots 대응 비교)
1. **가설 확증 (`Frozen-Parent Cancellation Confound`가 v2.4 내부 격차의 `76.3%`를 차지!)**:
   - 동결 부모의 강제 추론 출력을 끄는 것(`ParentON → ParentOFF`)만으로 `MedOFF`가 **`+0.1348 nats` (`4/4` 승, $d_z=+1.74$)** 개선되었고, `MedON`도 **`+0.0567 nats` (`4/4` 승, $d_z=+4.52$)** 즉시 개선되었다(`-0.3736 → -0.4303`).
   - 이에 따라 `MedON vs MedOFF` 격차는 `ParentON` 하의 **`+0.1024 nats`**에서 `ParentOFF` 하의 **`+0.0242 nats`**로 **`76.3%` 축소**되었다!
2. **핵심 긍정 발견 — 부모 강제 출력을 완전히 제거한 이후에도 잔여 지식 매개 이득이 `4/4` root에서 생존!**:
   - `ParentOFF_MedON (-0.4303)`은 동등 용량·동등 최적화 조건에서:
     - `ParentOFF_MedOFF (-0.4061)` 대비 **`+0.0242 nats` (`4/4` 승, $d_z=+1.15$)**,
     - `ParentOFF_MedShamPerStep (-0.3917)` 대비 **`+0.0385 nats` (`4/4` 승, $d_z=+1.27$)**,
     - 노름 누출까지 제거한 `ParentOFF_MedShamConstNorm (-0.3937)` 대비 **`+0.0366 nats` (`4/4` 승, $d_z=+1.24$)**를 기록했다!
   - 즉, v2.4의 실패 원인은 **조합 매개 자체가 불가능해서가 아니라, 동결 부모 출력의 강제 합산(`-0.135 nats` 페널티)과 공유 인코더 드리프트가 진짜 이득(`+0.037 nats`)을 압도해 버렸기 때문**이다.

---

## 2. Phase A2 — Train-Mode × Eval-Mode 교차 개입 분석 (`ParentOFF`)

- `3_ParentOFF_MedON`을 학습한 뒤 평가 시 매개 버스를 끄면(`MedOFF Eval`), AUC가 **`-0.4303 → -0.3761`** (`-0.0542 nats`, `4/4`)로 하락하며, 처음부터 `MedOFF`로 학습한 기준선(`-0.4061`)보다도 `-0.0299 nats` (`0/4`) 낮다.
- **해석**: 새로 학습된 조합 지식은 기저망으로만 증류된 것이 아니라 **기존 지식 표현을 읽는 조합 경로에 기능적으로 의존($K_2 = \mathcal{C}(K_1)$)**하고 있다. 따라서 차기 v2.5에서는 (i) 공통 평가 경로에서의 기저 전이 효과와 (ii) 불변 지식 뱅크에 의존하는 조합 지식의 독립 기여를 반드시 구분 평가해야 한다.

---

## 3. Phase A3 — 기존 v2.4 구현 8개 항목 감사 결과

| 감사 항목 | 실제 소스 확인 및 정량 측정 결과 | v2.5-RKI 필수 교정 |
|---|---|---|
| 1. `CERTIFIED` 온라인 Adam 덮어쓰기 | `train_on_block` 648행: 문맥 내 `CERTIFIED` 단위가 온라인 Adam에 포함되어 `E3` 반례가 이산 강등 없이 덮어써짐(`0/4`). | `CERTIFIED` 파라미터 **완전 불변 동결** + 반례 시 **강등 및 신규 Revision 분기**. |
| 2. 공유 GRU 변화에 따른 동결 단위 의미 드리프트 | **실측 확인**: 가중치를 동결해도 8블록 GRU 업데이트만으로 `ev_m1` 출력이 **`35.2%` 상대 L2 드리프트**(`44.7%, 47.1%, 36.7%, 12.6%`) 및 문맥 게이트 `0.033` 변동 발생! | 각 Revision이 **인코더 불변 다중-시간척도 감각운동 궤적 $\Psi(\tilde{x}_t)$** 위에서 작동 → **기능 드리프트 정확히 `0.0`**. |
| 3. `Blocked`의 옵티마이저 용량 비대칭 | `train_on_block` 600행: `Blocked`에서 `prior_parameters`를 Adam에서 제외. | 전 모드 동일 파라미터·동일 지속 Adam 옵티마이저 사용. |
| 4. 매 블록 Adam 재생성 | `train_on_block` 매 블록 `torch.optim.Adam(...)` 재생성 → 모멘텀 소실. | 생애·프로브 전체에 **지속 Adam 상태 유지**. |
| 5. Sham의 문맥·노름 정보 누출 | **실측 확인**: v2.4 `Sham_PerStepNorm`의 스텝별 L2 노름이 실제 문맥 게이트 $c_k$와 **`r = 0.893`**(`0.869~0.905`) 상관 누출! | **상수-RMS 노름 Sham (`corr = 0.0000`)** 도입 및 선형·비선형 MLP·dCor·노름 상관 4중 검증. |
| 6. 계산량 회계 정확성 | 후보 평가 FLOPs가 `eval_flops`에 합산되고, 경험량/후보평가/학습/검증 4축 분리가 불완전. | `env_steps`, `cand_eval_flops`, `train_flops`, `eval_flops`, `max_params`, `active_params` 6축 분리 기록. |
| 7. 능동 탐구 학습 vs 검증 경험 선택 | `run_cpu_dev_v24.py` S2에서 검증 배치(`vb`)도 `Active` 정책으로 수집해 내부 검증 분포가 편향될 여지 존재. | 외부 평가는 전-행동공간 고정 독립 개입 세트 유지; 내부 검증 배치와 학습 경험의 출처를 명시 분리. |
| 8. 동일 경험 교환(Yoked) provenance | `active_trajectory_sha256`는 학습 궤적만 해시. | 학습+검증 전체 궤적 SHA-256 동시 검증. |
