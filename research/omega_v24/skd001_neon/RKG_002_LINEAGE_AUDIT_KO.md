# RKG-002 제한적 계보·무결성 감사 보고서 (OMEGA v2.4 착수 전 기준선 고정)

- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 감사 대상(읽기 전용, 원본 무수정): `g:\내 드라이브\ProtoMind-Archive\omega_v23_rkg_followup_neon\`
- 감사 스크립트 및 원시 결과: `forensic/audit_rkg002_lineage.py`, `forensic/rkg002_lineage_audit.json`
- 원칙: RKG-002의 기존 소스·계약·100개 생애 결과는 일체 수정하거나 재실행하지 않는다. 확인된 계보 불확실성은 투명하게 기록한다.

---

## 1. 감사 항목 1 — `run_cpu_dev_rkg002.py` 151~152행 JSON 재사용 및 Sham 계보 혼합

- **판정: `MIXED_PROVENANCE_CONFIRMED` (ExpA `InfoDestroyed_Sham` 계보 혼합 확인)**
- **직접 증거**:
  1. `run_cpu_dev_rkg002.py` 151~152행은 `out_path.exists() and not spec.get('overwrite', False)`만 검사하며 **소스 SHA-256 해시를 검사하지 않는다**. 100개 작업 JSON 내부에도 `source_sha256` 필드가 존재하지 않는다.
  2. 파일 수정 시각(`mtime`) 대조 결과:
     - `src/rkg_interventions_v23_next.py` 최종 수정: `2026-11-27T16:49:45`
     - **최초 작업 JSON** (`expA__rkg_3stage__C0_Replay_Monolithic__r51002.json`): `2026-11-27T16:54:02`
     - **`src/omega_v23_rpc_core.py` 최종 수정 (Sham 고정 테이블 길이 패치)**: **`2026-11-27T17:22:44`**
     - `reports/v23_rpc_mech_verification_cpu.json`: `2026-11-27T17:23:19`
     - **최종 작업 JSON** (`expA__rkg_3stage__L_Legacy_B3_RKOA__r51004.json`): `2026-11-27T17:35:38`
  3. **정량 분류**:
     - **97/100개 작업 JSON**(`16:54:02` ~ `17:22:23`): `17:22:44` 패치 **이전** 코어로 실행 후 재사용됨 (`M_Unified_RPC`, `A_Provisional_Only`, `L_Legacy_C3`, `L_Legacy_B3_r51001` 포함).
     - **3/100개 작업 JSON**(`17:33:11` ~ `17:35:38`): `17:22:44` 패치 **이후** 코어로 실행됨 (`L_Legacy_B3_RKOA` roots `51003, 51002, 51004`).
- **영향 범위 및 불확실성 명시**:
  - `17:22:44` 패치는 `InfoDestroyed_Sham` 경로의 step-indexed 난수 테이블 크기(`table_len = max(64, step_offset + T)`) 보정에 한정되었으므로 `Normal`, `Acq_Blocked`, `C0`, `C2`, `ExpC`, `ExpD`의 계산 경로는 동일하나, **JSON 파일 자체에 소스 해시가 기록되지 않았으므로 ExpA `InfoDestroyed_Sham` 비교는 `MIXED_PROVENANCE (UNCERTAIN_LINEAGE)`로 공식 표기**한다.
  - **v2.4 의무 교정**: 모든 작업 JSON에 `source_sha256`, `env_sha256`, `contract_sha256`, `runtime_env`를 필수 기록하고, 해시가 1비트라도 불일치하면 기존 JSON 재사용을 **즉시 거부(fail-closed)**한다.

---

## 2. 감사 항목 2 — `C0_Replay_Monolithic` 대비 승수 정정

- **이전 서술 오류 교정**: RKG-002 분석 서술에서 "`C0_Replay_Monolithic`이 4/4 root 전원에서 모든 모듈형 아키텍처를 압도했다"고 과잉 일반화했으나, 실제 원시 4-root 집계는 다음과 같다.

| 비교군 | `ExpA AUC_learn` 대 C0 승수 | `ExpA Balanced End` 대 C0 승수 | `ExpC coupled_e3` 대 C0 승수 |
|---|---:|---:|---:|
| **`L_Legacy_B3_RKOA`** | **`1/4`** (`r51003`: `-0.5357` vs `-0.3750`, Δ=`-0.1607`) | `0/4` | `0/4` |
| `L_Legacy_C3_CKP_EBRD` | **`1/4`** | `1/4` | — |
| **`M_Unified_RPC`** | **`0/4`** (`r51001..51004` 모두 패배) | `2/4` (`r51002, r51003`) | `2/4` |
| `A_Provisional_Only` | `0/4` | `1/4` | — |
| `C2_Replay_Only` | `0/4` | `2/4` | `0/4` |

- 따라서 핵심 과학 결론("`M_Unified_RPC`는 `ExpA AUC_learn`에서 `C0`에 `0/4` 패배, `L_Legacy_B3`는 `1/4` 승리에 그침")을 정확한 승수로 교정 보존한다.

---

## 3. 감사 항목 3 — 자원 예산 회계 분리 (최대 파라미터 / 활성 파라미터 / FLOPs / 경험량)

- RKG-002 원시 JSON(`params`, `macs`) 감사 결과:
  - `C0_Replay_Monolithic`: `theta_active_now = 18,452`, `theta_total_upper_bound = 18,452`, `active_step_macs = 25,664`.
  - `M_Unified_RPC`: ExpA 평균 활성 파라미터 **`11,071`** (단일 root 종료 예: `theta_active_now = 10,374`, `theta_base = 8,980`, `theta_total_upper_bound = 17,344`), `base_step_macs = 16,352`, `upper_6slot_macs = 23,954`.
  - **누락된 회계**: RKG-002는 **누적 학습 FLOPs(`train_flops`)**, **누적 평가 FLOPs(`eval_flops`)**, **총 경험 스텝 수(`env_steps_experienced`)**를 분리 기록하지 않았으며, 상한 예산(`18.4k` vs `17.3k`)만 맞췄을 뿐 **실현 활성 파라미터(`18.4k` vs `11.1k`) 일치 Monolithic 대조군**이 없었다.
- **v2.4 의무 교정**:
  1. `Monolithic_MaxMatched` (최대 파라미터 상한 일치)와 **`Monolithic_ActiveMatched`** (실현 활성 파라미터 수준 일치)를 모두 대조군으로 포함한다.
  2. 모든 작업 JSON에 `max_params`, `active_params`, `train_flops_est`, `eval_flops_est`, `env_steps_train`, `env_steps_probe`를 분리 기록한다.

---

## 4. 감사 항목 4 — 음수 NLL 상대 개선율 정의 오류 교정

- 연속 가우시안 NLL $\ell = \tfrac{1}{2}(\log(2\pi\sigma^2) + e^2/\sigma^2)$은 $\sigma < 1/\sqrt{2\pi} \approx 0.3989$일 때 **음수**가 된다.
- 이때 상대 개선율 $(\text{NLL}_{\text{ctrl}} - \text{NLL}_{\text{norm}}) / \text{NLL}_{\text{ctrl}}$을 사용하면 **부호가 뒤집히고(`-0.0371` while Normal is better by `+0.0108 nats`!) 0 근방에서 발산**하며, $|\text{NLL}_{\text{ctrl}}|$로 나눠도 상수 이동(shift)에 불변이 아니다.
- **v2.4 의무 지표 규약**:
  1. **1차 핵심 지표**: **절대 대응 효과 크기** $\Delta_{\text{NLL}} = \text{NLL}_{\text{control}} - \text{NLL}_{\text{target}}$ (단위: **nats**, 양수 = target 우수).
  2. **보조 무차원 지표**: 대응 표준화 효과 크기 **Paired Cohen's $d_z = \bar{\Delta} / s_{\Delta}$**, 승률(`wins/N`), 및 비음수 무차원 오차 **정규화 MSE(NMSE) / $R^2$ 변화량**.
