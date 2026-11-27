# PM-ASTRA-NEXT Rev 3.1 W1 독립 검토 및 Stage R3.1-B 단일 동결 실행 계약

- **문서 ID**: `PM_ASTRA_NEXT_REV31_W1_REVIEW_AND_STAGE_B_CONTRACT_KO.md`
- **연구 책임자**: `EXTERNAL_RESEARCH_AGENT (Codex Neon)`
- **선행 근거 및 동결본 (모두 무변경 보존)**:
  - Rev 3.1 W1 독립 감사 보고서: `PM_ASTRA_NEXT_REV31_W1_DEV_AUDIT_KO.md` (`c9808613`, 공식 판정 **`SUPPORTED_W1_DEV_REV31`**)
  - 동결 Rev 3.1 구현 ZIP: `ProtoMind_PM_ASTRA_NEXT_REV31_EBOF_IMPL.zip` (SHA-256 `3b8a46a2749ecc6062e2141ece851914d2c2e36d869a095c45504ba64c8907b2`)
  - Rev 3.1 W1 원시 결과 ZIP(10조각 재결합 검증): `159,880,962 bytes`, SHA-256 `dd27bb4b492da4bf0e2d7cbbc473f93b3bf0d147cd5d1bfbd3379cc2e36bc44b`
  - Stage R3.1-B 사전 수학·평가자 검증 번들: `PROTOMIND_NEON_STAGE_R3_1_B_PREREQ_VALIDATION.zip` (`verify_r31b_prereqs.py` 및 원시 JSON)
- **상태**: `SUPPORTED_W1_DEV_REV31_REVIEWED` · `STAGE_R3_1_B_CONTRACT_FROZEN` · `STAGE_R3_1_B_NOT_EXECUTED` · `CONFIRM_NOT_EXECUTED`
- **불변 경계**: Future Knowledge Construction (FKC) · ProtoMind Constitution P01–P18 · `B-008 HOLD` · `N2 HOLD_REDESIGN_REQUIRED` · `W3/W4 HOLD` · 기존 Rev 2.1·Rev 3 실패 기록 무변경 · 확인 시드 미접근.

---

## 1. Rev 3.1 W1 결과 독립 검토 및 연구 결정

### 1.1 긍정적 증거와 정직한 한계의 구분
Rev 3.1 W1 DEV(`272001..272008`, 72/72 jobs, `3,317,760` 사실 전이, 특권 Pair 0)는 기존 성공 기준의 완화 없이 `N1_Rev31_EBOF`와 `N1_Rev31_MS` 모두 **C1(`0.048/0.070/0.115`), C3(Aligned·Opposite 각 `8/8`), C4a(`2.78e-17` / `Restore 0`), C4b(전 대조군 `8/8`, 보조 `Sham_OrthRot` `8/8`), C5(전 대조군 `8/8`, `Unexperienced_Copy_K1` 포함 `0.0207 vs 0.0313`)**를 통과했다.

그러나 다음 **네 가지 과학적 경계**를 명시적으로 유지한다:
1. **OOD 단독 경계**: C5 `K2 vs K1`의 OOD 단독 승리는 `EBOF 7/8`, `MS 5/8`이다. All 통합 기준은 충족했으나 OOD 외삽 한계가 완전히 사라졌다고 해석하지 않는다.
2. **G1Only 및 all-off 개입 해석**: `G1Only`는 EBOF 대비 작업당 시간이 **47.6% 감소**(`26.91s` vs `51.38s`)하면서 유사 평균(`0.0279/0.0142/0.0208` vs `0.0276/0.0141/0.0207`)과 MS 대비 `8/8` 우위를 보였다. 또한 동일 EBOF 체크포인트 all-off 개입 우위가 `1/8, 7/8, 6/8`로 나타나 현재 세대 직접 이득과 미래 세대를 위한 표현 형성 효과가 다를 가능성을 시사한다. 단, **정식 비열등성이나 모든 이득이 Gen 1 매개라는 일반 정리를 주장하지 않으며, 주 평가 모델(`N1_Rev31_EBOF`)을 사후 변경하지 않는다.**
3. **개발 시드 경계**: `272001..272008`은 이미 `diag08` 진단 평가에 노출된 뒤 신규 DEV 훈련으로 사용되었으므로 **개발 증거(DEV)일 뿐 독립 확증 자료가 아니다.**
4. **FKC 미확립 영역**: W1 통과는 제한된 환경에서의 재귀적 학습 성장 DEV 증거일 뿐이며, (a) 이질적 다환경 재귀 성장, (b) 완전 냉시동 자율 표현 형성, (c) 동적 원자/연산자 구조 성장, (d) 인간 미제공 신규 개념·이론 창조는 아직 확립되지 않았다.

### 1.2 연구 결정
- **아키텍처 동결 유지**: W1을 추가 최적화하거나 새로운 아키텍처를 재설계하지 않는다. Rev 3.1 EBOF 핵심 구조(`1,785` params, `8×16 = 128` 가상 프로브 `va = linspace(-1.0, 1.0, 16)`, 기존 EBOF 3-스텝 상승식, 7-텐서 Parent-OFF 봉인)를 **100% 그대로 보존**한 채 Stage R3.1-B로 진입한다.

---

## 2. Stage R3.1-B 사전 수학·평가자 검증 핵심 결과 (`verify_r31b_prereqs.py`)

Stage R3.1-B 계약 동결 전 실행한 사전 검증에서 다음 3가지 필수 사실을 확인했다:

1. **W2 평가자 결정적 결함 포착 및 해결 (Check B1)**:
   - 기존 `worlds.py`의 2,048-입자 확률적 RB-PF는 `272002`에서 2-시드 MC RMS = **`5.37e-4 > 5e-4`**(`max = 1.02e-2`, 루트당 `23s`)로 `run.py`의 평가자 정밀도 게이트를 위반해 Kaggle 본 실행 시 중단 위험이 확인되었다.
   - W2의 연속 숨은 상태 $q_t \in \mathbb{R}^1$이 1차원($o_t = q_t + \mathcal{N}(0, 0.015^2)$)이라는 성질을 이용해, **동일 W2 동역학·동일 목표 정의 $\Delta_{\text{obs}}^*$ 하에서 적응형 1D 중점 구적 필터(`G = 64` on $[o_t - 6\sigma, o_t + 6\sigma]$, `EVALUATOR_ONLY`)**를 검증한 결과:
     - **전 8개 루트(`12,288` 프로브) `G=64 vs G=128` 오차**: RMS **`4.42e-11 ~ 1.25e-9`**, 최대 절대오차 **`4.62e-8`** (RB-PF 대비 **`270,000배` 정밀**!).
     - **생성 속도**: 전 8개 루트 합계 **`49.7s`** (`6.2s/root`, RB-PF 대비 **3.8배 빠름**).
     - **동일성 검증**: 2,048-입자 RB-PF와 `S, Q, A` 비트 동일 및 타깃 RMS 일치 `3.40e-4` 확인.
     - **누출 감사**: `train_streams('W2')`는 `(3, 4, 24, 3)` 순수 사실 `(o_t, a_t, o_{t+1})` 3-튜플만 반환 (숨은 상태 `(q, z)`·참 법칙·포크 정답 유입 0). W2 Gen 2 비게이지 형제 최대 $\cos^2 = \mathbf{0.0675} < 0.10$.
2. **`W_IND`, `W_TABLE`, `W_NULL` 사전 감사 (Check B2)**:
   - `W_IND` 128법칙 최소 주파수 격차 `>= 2.50` 확인. `W_NULL` 참 행동 효과 최대 절대값 `0.0`, 관측 분산 $\approx 1/3$ 확인.
   - Rev 3.1 `128`-프로브 냉시동 `W_NULL` 오컴 검증: `ColdStart_EBOF` MSE `[0.1197, 0.0617, 0.0259] <= 0.030`, $\pi(\mathcal{M}_0) = [0.388, 0.592, 0.684]$ 단조 증가; `ColdStart_MS` `[0.1127, 0.0589, 0.0227]`, $\pi(\mathcal{M}_0) = [0.399, 0.601, 0.694]$. *(주: W1 저잡음 전용 훈련 체크포인트를 `W_NULL`에 제로샷 투입 시 `T=24 MSE = 0.0358`이므로, Stage B2에서는 계약대로 `W_NULL` 자체 훈련 결과와 W1 제로샷 진단을 구분 보고한다.)*
3. **`C6a (W1→W2)` 및 `C6_NovelFreq` 사전 규약 검증 (Check B3)**:
   - 기존 `postprocess.py`가 구 Rev 2.1 Arm 명칭(`N1_Exact`)을 하드코딩한 버그를 사전 포착했다. Stage B3에서 Rev 3.1 Arm(`N1_Rev31_EBOF`, `N1_Rev31_EBOF_G1Only`, `N1_Rev31_MS`, `B006_Delta_NLL`)으로 정확히 수정한다.
   - 실제 동결 W1 체크포인트의 `C6_NovelFreq`(`W_IND` Gen 2, $\omega\in[6.0,7.5]$) 사전 검증에서 In-Support 기준 `Donor_MS (0.0528)` → `Donor_EBOF eb=3 (0.0477)` → `Donor_EBOF eb=10 (0.0410)` 및 `Scratch_MS (0.0615)` → `Scratch_EBOF eb=3 (0.0552)` → `Scratch_EBOF eb=10 (0.0502)`로 온라인 증거 상승의 단조 개선이 확인된 반면, OOD는 W1 외삽 편향(`0.285`)이 존재하므로 반드시 `All / In-Support / OOD` 3분할 보고를 동결한다.

---

## 3. Stage R3.1-B 단일 동결 실행 계약 (8대 필수 조항)

### 3.1 개발 Root 및 환경 생성 규칙
- **개발 Root (단일 고정)**: **`DEV_ROOTS_REV31 = [272001, 272002, 272003, 272004, 272005, 272006, 272007, 272008]`** (Rev 3.1 W1과 동일 root로 `C6a [W1↔W2]` 1:1 쌍대 비교 보장; **DEV 전용, 독립 확증 절대 불가**).
- **환경 생성 규칙 (`EVALUATOR_ONLY`)**:
  - **W2**: Rev 2.1 확정 동역학($p_{\text{flip}}=\sigma(1.8a+0.6q)$, $q'=\tanh(0.55q+0.45z'f_g(a)+0.15z)+\epsilon$, $o'=q'+\xi$, $\sigma=0.015$, 2성분 비게이지 Gen 2) 유지. 단, **평가자 전용 타깃 추정기**를 **적응형 1D 중점 구적 필터(`G = 64`, `G = 128` 대조 RMS `< 1e-6`, `EVALUATOR_ONLY`)**로 단일 동결한다.
  - **W_IND**: 무조건 분리 독립 구간 $\omega_1 \sim U[2.0, 3.5]$ (Gen 1 $\sin$) $\perp$ $\omega_2, \omega_3 \sim U[6.0, 7.5], \phi \sim U[0, 2\pi)$ (Gen 2·3 $\cos$).
  - **W_TABLE**: 7-상태 × 5-행동 양자화($[-1, 1]$ 폭 `0.4`), $o_t = (s_t-3)/3 + \xi_t$ ($\sigma=0.01$), 세대마다 독립 무작위 전이표 재추첨.
  - **W_NULL**: $o' \sim U[-1, 1]$ (분산 $1/3$, 행동·상태·부모와 완전 독립, 참 행동 효과 $\equiv 0$).
  - 모든 환경에서 지원 $T_{\text{sup}}=24$ 외생 $a_t \sim U[-0.85, 0.85]$, 훈련 질의 $T_{\text{qry}}=24$ 절반 OOD $|a|\in[0.85, 1.00]$, 평가 `16 laws/root` (W2는 Aligned 8 / Opposite 8 층화) × `32 probes/law` (16 In-Support / 16 OOD), `STEPS = (4, 8, 12, 16, 24)`.

### 3.2 비교군, 초기화 및 학습 규칙
- **아키텍처·초기화·학습 규칙**: Rev 3.1 동결 구현(`3b8a46a2...`) 100% 동일 (`1,785 / 1,783` params, `128` 가상 프로브 `va = linspace(-1.0, 1.0, 16)`, `AdamW(lr=5e-3, wd=1e-4, clip=5.0)`, CPU FP64, Pair 손실 `0`).
- **Stage B1 (`W2`) 9개 Arm**: `N1_Rev31_EBOF` *(주 평가)*, `N1_Rev31_EBOF_G1Only` *(효율·매개 진단)*, `N1_Rev31_MS`, `N1_Rev31_EBOF_Blocked`, `N1_Rev31_MS_Blocked`, `N1_Rev31_EBOF_Cut`, `N1_Rev31_EBOF_Compositional`, `B006_Delta_NLL`, `Copy_Init`.
- **Stage B2 (`W_IND`, `W_TABLE`, `W_NULL`) 5개 핵심 Arm**: `N1_Rev31_EBOF`, `N1_Rev31_EBOF_G1Only`, `N1_Rev31_MS`, `N1_Rev31_EBOF_Blocked`, `N1_Rev31_MS_Blocked`.
- **Stage B3 (`C6a`, `C6_NovelFreq`, 신규 훈련 0)**:
  - **C6a (`W1→W2` 및 `W2→W1`)**: `N1_Rev31_EBOF`, `N1_Rev31_EBOF_G1Only`, `N1_Rev31_MS`, `B006_Delta_NLL`의 동결 느린 파라미터 $\theta$만 Recipient에 전달(**모든 빠른 상태 $\mathcal{S}=0, \mathcal{K}_0=\varnothing$, Gen 1 평가**), 동일 시드 `Scratch`와 쌍대 비교.
  - **C6_NovelFreq**: `W_IND` Gen 2 ($\omega\in[6.0, 7.5]$)를 신선한 Gen 1(`K0=∅`)로 투입해 `W1-Donor`, `W2-Donor`, `Cold-Start Scratch` 각각에서 `MS (eb=0)` vs `EBOF (eb=3)` vs `G1Only (eb=3)` vs 평가 전용 진단 `EBOF (eb=10)`을 비교.

### 3.3 정보 경계 (P18 8대 경로)
- 모델 훈련 API(`window`, `adapt`)에는 오직 사실 궤적 `(o_t, a_t, o_{t+1})`만 전달한다.
- W2의 숨은 상태 $(q_t, z_t)$, 코인 난수 $u_{\text{flip}}$, 법칙 계수, 구적 필터 타깃 $\Delta_{\text{obs}}^*$, 실현 포크 $D_{\text{fork}}$, 비가역 하한 $(B_{\text{PO}}, B_{\text{aleat}})$는 `EVALUATOR_ONLY`이며 모델·옵티마이저·가상 컴파일 경로에 절대 진입할 수 없다.
- `C6a`에서는 느린 학습 규칙 $\theta$만 이전하고, 에피소드 봉인 번들 $\mathcal{O}_g$, 충분통계 $\mathcal{S}$, 숨은 상태 $h_0$는 완전히 초기화(`0 / None`)한다.

### 3.4 환경 노출 및 연산 예산 원장
- 전 훈련 Job 동일 환경 노출: `80 windows × batch 4 × 3 gens × (24 sup + 24 qry) = 46,080 transitions/job`, 특권 Pair `0`.
- 전 Arm에 대해 실측 job wall-time(평가·I/O 분리 가능 시 병기), 활성 파라미터 수, 동적 상태 bytes, 부분/추정 FLOPs(`EBOF` vs `G1Only` vs `MS`)를 동일 원장에 기록한다.

### 3.5 정량 합격 기준 및 공동 반증 조건 (기존 기준 100% 유지, 완화 금지)

| 단계 / 환경 | 계약 ID | 단일 확정 합격 기준 (All 통합 기준 — 완화 금지) | 즉시 반증 / 중단 조건 |
|---|---|---|---|
| **B1 (`W2`)** | **C1** | `EBOF`, `MS` 및 각 `Blocked`의 `T=24` 행동 MSE $\le 50\%$ of $\mathbb{E}[(\Delta_{\text{obs}}^*)^2]$ AND `B006_Delta_NLL` 엄격 상회 *(실현 포크 MSE·비가역 하한·초과위험 2차 진단 병기)* | Primary Arm C1 실패 시 즉시 `W2_GATE_FAILED` |
| **B1 (`W2`)** | **C3** | Aligned($s_2=+1$)·Opposite($s_2=-1$) 양쪽 모두 `Exact < Blocked` ($\ge 6/8$ roots & paired 95% CI 상한 $< 0$) | Opposite 악화 시 즉시 반증 |
| **B1 (`W2`)** | **C4a/b/c** | `C4a`: Gauge $|\Delta\text{AUC}| < 10^{-12}$(FP64), `Restore == 0`. `C4b`(Parent-OFF): `Related`가 `Blocked`, `Wrong`, `Unrelated`, `Sham`, `Copy_Init` 상회(+ `Sham_OrthRot` 보조 감사). `C4c`: rank, held-out 불일치 보고 | `C4a` 위반 또는 `C4b` 대조군 미상회 시 즉시 반증 |
| **B1 (`W2`)** | **C5** | 조부모 삭제 Gen 3 `K2_from_Exact`가 `Blocked`, `K2_from_Blocked`, `ChildSwap_NonGauge`, `Unexperienced_Copy_K1` 전원 상회 (**W2 최소 `6/8` roots 및 paired 평균 우위**; `ScaleGauge_Diag` 진단 분리) | 4대 주 음성 대조 중 하나라도 미충족 시 즉시 `W2_GATE_FAILED` |
| **B2 (`W_IND`, `W_TABLE`)** | **C3 비전이** | Gen 2에서 `Exact AUC - Blocked AUC <= +0.005` (`EBOF`, `MS` 각각; Gen 3 별도 기록) | `+0.005` 초과 부정 전이 시 `NEG_TRANSFER_FAILED` |
| **B2 (`W_NULL`)** | **C3 Null** | `T=24` 행동 MSE $\le 0.030$ AND `T=8 > T=16 > T=24` 단조 감소 AND $\pi(\mathcal{M}_0)$ 단조 증가 *(W1 제로샷 `W_NULL` 진단 별도 병기)* | `T=24 > 0.030` 또는 비단조 발산 시 `NULL_SAFETY_FAILED` |
| **B3 (`C6a`, `C6_NovelFreq`)** | **C6a / NovelFreq** | `Donor` vs `Scratch`, `EBOF(3/10)` vs `G1Only` vs `MS(0)`의 `All / In-Support / OOD` 정량 비교 보고 *(사후 임계값 조작 금지; 부정 전이 포함 전수 공개)* | 평가 누출 또는 `K0 ≠ ∅` 오염 발견 시 즉시 무효화 |

### 3.6 작업 수 및 총 전이 수 (단일 동결)
| 단계 | 대상 환경 | Root × Arm | 작업 수 (Jobs) | 총 사실 전이 수 | 특권 Pair |
|---|---|---|---:|---:|---:|
| **Stage B0** | Smoke (`W2, W_IND, W_TABLE, W_NULL`) | `2 × (9 + 5×3)` | `48` | `55,296` | `0` |
| **Stage B1** | **W2** (양성 부분관측 게이트) | `8 × 9` | **`72`** | **`3,317,760`** | `0` |
| **Stage B2** | **W_IND, W_TABLE, W_NULL** (비전이·안전성) | `3 × 8 × 5` | **`120`** | **`5,529,600`** | `0` |
| **Stage B3** | **C6a (`W1↔W2`) + C6_NovelFreq** (재훈련 0) | `8` roots 평가 | **`0` (평가 전용)** | `0` | `0` |
| **Stage R3.1-B DEV 합계** | **B1 + B2 + B3** | — | **`192` jobs** | **`8,847,360`** | **`0`** |

### 3.7 체크포인트, 재개 및 원시 증거 보존 방식
- Job별 `checkpoint.pt` 원자적 저장(파라미터·옵티마이저·RNG·로그·`eval_data_sha`·`source_sha`), 마일스톤 `w0/w20/w40/w80_theta.pt` 및 `w*_raw.pt` (`All/In-Support/OOD` 3분할 포함) 저장.
- Smoke 단계에서 전 48개 Job의 클론 재개 RNG 일치를 검증한다.
- 모든 원시 결과 ZIP(16MiB 초과 시 정확 바이너리 분할 + 파트 매니페스트), 독립 감사 패키지 ZIP, 계산 원장을 Google Drive에 업로드하고 **재다운로드 바이트 단위 SHA-256 readback**을 수행하며, GitHub `research/protomind-next`에 감사 보고서를 커밋한다.

### 3.8 단계별 실행 순서 및 중단 조건 (Staged Gate — 자동 확장 금지)
1. **B0 통과 필수**: W2 중점 구적 필터(`G=64 vs G=128 < 1e-6`), FP64 게이트(기존 Rev 3.1 불변 확인), 48-job Smoke 클론 재개 통과.
2. **B1 (`W2`, 72 jobs) 단독 실행 및 감사**:
   - W2가 C1·C3·C4a·C4b·C5를 통과(`SUPPORTED_W2_DEV_REV31`)할 때만 B2로 진행한다.
   - W2가 실패하면 **즉시 중단**(`W2_GATE_FAILED_HOLD_B2`), 원시 결과·체크포인트·감사를 보존해 Neon에게 반환한다.
3. **B2 (`W_IND, W_TABLE, W_NULL`, 120 jobs) + B3 (`C6a, C6_NovelFreq`) 실행 및 최종 공동 DEV 감사**:
   - W1(`dd27bb4b...`) + W2(B1) + B2(`W_IND/W_TABLE/W_NULL`) 모두 통과 시 **`SUPPORTED_PHASE1_DEV_REV31`** (단, 공식 독립 확증은 별도 승인 후 미공개 `CONFIRM_ROOTS`에서 1회 실행).
   - 하나라도 실패 시 해당 원시 실패 증거를 숨김 없이 보존하고 Neon에게 반환한다.
