# PM-ASTRA-NEXT Rev 3.1 기술 명세 보완 및 전향적 DEV 실험 계약 (단일 동결판)

- **문서 ID**: `PM_ASTRA_NEXT_REV3_1_SPEC_AND_CONTRACT_ADDENDUM_KO.md`
- **선행 동결본 (무변경 보존)**:
  - `PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV3_EBOF.md` (`13ad30f6`)
  - `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV3.md` (`13ad30f6`)
- **이론 근거**: `PROTOMIND_NEON_FOUNDATIONAL_RESEARCH_004_KO.md` (`diag06`~`diag08`, 정리 1)
- **설계 출처**: `EXTERNAL_RESEARCH_AGENT (Codex Neon)`
- **상태**: `SPEC_AND_CONTRACT_FROZEN_REV3_1` · `MECHANISM_PASS_REV3_1` · `REV3_W1_FAILED_PRESERVED` · `DEV_REV31_NOT_EXECUTED` · `CONFIRM_NOT_EXECUTED`

---

## 1. Rev 3 → Rev 3.1 기술 명세 보완 (단일 항목, 파라미터 수 불변 `1,785`)

Rev 3 `DCOPLCoreNIG_Rev3_EBOF`의 모든 아키텍처·초기화·NIG BMA·내부 EBOF 상승식·7-텐서 봉인 구조는 **100% 그대로 유지**하며, 정리 1(스펙트럼 에일리어싱 및 경계 투영 폭주 정리)에 근거한 **단 하나의 컴파일러 규약**만 보완한다:

- **가상 컴파일 프로브 격자 (Rev 3.1 확정)**:
  - 변경 전(Rev 2/3): `M = min(T, 8)` 상태 × `n_va = 8` 행동 (`torch.linspace(-0.90, 0.90, 8)` $\implies 64$ 프로브, $\omega_{\text{Nyq}} = 12.22\text{ rad}$, $|a|\in(0.90, 1.00]$ 미포괄).
  - **변경 후(Rev 3.1)**: `M = min(T, 8)` 상태 × **`n_va = 16` 행동 (`torch.linspace(-1.00, 1.00, 16)`)** $\implies$ `128` 카르테시안 프로브 ($\omega_{\text{Nyq}} = 23.56\text{ rad}$, 전 행동 인터페이스 $[-1, 1]$ 완전 포괄).
  - **불변 조건**: 추가 환경 전이 `0`, 평가자 라벨 접근 `0`, 도메인 수식 주입 `0`, 모델 파라미터 `1,785`개 동일, Parent-OFF `g_read=0` 동일.
  - **Sham 감사 정합**: `evaluation.py`의 `Sham` 직교 그람 반사 역시 동일한 `va = linspace(-1.00, 1.00, 16)` 가상 격자에서 계산한다. (또한 `Sham`의 near-gauge 한계를 보완하기 위해 기존 Gram 반사에 더해, **가상 출력 RMS를 일치시킨 비동치 무작위 직교 회전 `Sham_OrthRot`** — `cos^2 < 0.25` — 을 보조 진단으로 병기한다.)
- **FP64 강화 게이트 (`diag08 Part 4` 검증 기준선)**:
  - `G1_AD_FD`: `abs < 1e-9` (실측 `3.43e-11`, `rel = 1.45e-8`)
  - `G2_ZERO_PARENT`: `< 1e-13` (실측 `3.86e-15`)
  - `G2B_SIGN_GAUGE`: `< 1e-13` (실측 `w = 5.51e-15`, `pi = 1.55e-15`)
  - `G3_STATE_IMMUT` / `G4_SERIAL_ISO` / `G6_INFO_BOUNDARY (all 7 tensors)`: `== 0.0` (실측 전부 `0.0`)
  - `G7_SPECTRAL_RANK`: `> 1.50` (실측 `[1.821, 1.823, 1.815]`) + `G_EBOF_OCCAM` (`W_NULL T=24 MSE <= 0.030`).

---

## 2. 전향적 신규 DEV 실험 계약 (사후 과적합 원천 차단)

### 2.1 신규 사전 동결 DEV 시드 (관측 완료 `271001..271008`과 완전 분리, 확인 시드 미접근!)
- **기존 관측 시드 (참조 보존만, 신규 통과 판정에 재사용 금지)**: `DEV_ROOTS_REV3_OBS = [271001..271008]` (Rev 3 공식 판정 `W1_GATE_FAILED_HOLD_OTHER_SHARDS` 무변경 보존).
- **Rev 3.1 전향적 DEV 시드 (신규 사전 동결)**:
  - **`DEV_ROOTS_REV31 = [272001, 272002, 272003, 272004, 272005, 272006, 272007, 272008]`** (**8개 신규 독립 root**, 훈련·평가 전 과정이 `271001..271008`과 완전히 독립!).
  - **독립 확증 시드 (`CONFIRM_ROOTS`, 예: `280001+`)**: Phase 1 전 가족 DEV 완료 및 별도 승인 전까지 **절대 생성·접근 금지**.

### 2.2 단일 동결 예산, Arm 매트릭스 및 단계별 게이트
- **훈련 예산**: `80 windows × batch 4 × 3 gens × (24 sup + 24 qry) = 46,080 transitions/job`, `AdamW(lr = 5e-3, wd = 1e-4, clip = 5.0)`, 마일스톤 `0 / 20 / 40 / 80`, CPU FP64 (Rev 3와 100% 동일).
- **합격 기준 (완화 절대 금지)**: Rev 2.1 / Rev 3의 **C1(`<= 50%` All 통합), C3(Aligned·Opposite 6/8 & CI<0), C4a, C4b(All 통합), C5(W1 7/8, W2 6/8 — `Unexperienced_Copy_K1` 포함 전원 우위)** 기준을 100% 그대로 유지한다.
- **Stage R3.1-A (전향적 W1 게이트 샤드 — `8 roots × 8 arms = 64 jobs`)**:
  1. `N1_Rev31_EBOF` (`eb = (3, 3, 3)`, `1,785` params) — 주 평가 Arm
  2. `N1_Rev31_EBOF_G1Only` (`eb = (3, 0, 0)`, `1,785` params) — **연산량 공정 비교 & 재귀 매개 분리 Arm** (`diag07` 발견 검증!)
  3. `N1_Rev31_MS` (`eb = (0, 0, 0)`, `1,783` params) — 내부 기저 적응 0 대조군
  4. `N1_Rev31_EBOF_Blocked` (`eb = (3, 3, 3)`, 부모 차단)
  5. `N1_Rev31_MS_Blocked` (`eb = (0, 0, 0)`, 부모 차단)
  6. `N1_Rev31_EBOF_Cut` (`detach_bundle`, 세대 간 메타그래디언트 절단 대조)
  7. `N1_Rev31_EBOF_Compositional` (교사 직접 예측 대조)
  8. `B006_Delta_NLL` (외부 단일 궤적 공정 기준선, + `Copy_Init`은 별도 9번째 Arm 포함해 총 **72 jobs**로 Rev 3와 정확 동일 규모 유지!)
  - **필수 원장**: 전 Arm에 대해 `All / In-Support / OOD` 3분할 원장, `teacher-sealed discrepancy`, **실측 wall-time 및 추정 FLOPs/MAC 비율(`EBOF` vs `EBOF_G1Only` vs `MS`)**을 기록한다.
- **Stage R3.1-B (게이트 통과 후 확장 — 자동 실행 금지, 감사 후 승인 진행)**:
  - `Stage R3.1-A`가 `DEV_ROOTS_REV31`에서 **C1, C3, C4a, C4b, C5 전원 통과(`SUPPORTED_W1_DEV_REV31`)**한 경우에만 **W2, W_IND, W_TABLE, W_NULL, C6a(`W1↔W2`), C6_NovelFreq(`ω∈[6.0,7.5]`)**로 확장한다.
- **보류 유지**: `B-008 HOLD`, `N2 HOLD_REDESIGN_REQUIRED`, `W3/W4 HOLD`, 확인 시드 미접근.
