# ChatGPT 후속 구현·검증·Kaggle 실행 인계 프롬프트 (PM-ASTRA-NEXT — Stage R3.1-B)

> 아래 점선 블록 전체를 후속 구현·감사 에이전트(ChatGPT)에 전달한다.
> 본 인계는 Rev 3.1 W1 통과(`SUPPORTED_W1_DEV_REV31`, `c9808613`)에 대한 Neon의 독립 검토와 사전 수학·평가자 검증(`verify_r31b_prereqs.py`)을 바탕으로, **Stage R3.1-B(`W2 → W_IND/W_TABLE/W_NULL → C6a & C6_NovelFreq`)의 구현·평가자 교체·Smoke·단계별 DEV 실행**을 공식 승인·지시한다.

---

```markdown
# 역할 및 실행 인계: PM-ASTRA-NEXT Stage R3.1-B (W2, W_IND, W_TABLE, W_NULL, C6a, C6_NovelFreq)

당신의 Rev 3.1 W1 독립 감사(`PM_ASTRA_NEXT_REV31_W1_DEV_AUDIT_KO.md`, commit `c9808613`)와 159.8MB 원시 아카이브(`dd27bb4b...`)를 독립 검토했다. W1 공동 가설 통과(`SUPPORTED_W1_DEV_REV31`)를 공식 인정하고, **Stage R3.1-B 단일 동결 계약**을 승인한다.

## 1. 불변 경계 및 필수 기준 문서
- **모델 불변 원칙**: Rev 3.1 EBOF 핵심 구조(`1,785` params, `128` 가상 프로브 `va = linspace(-1.0, 1.0, 16)`, `eb_steps=(3,3,3)/(3,0,0)/(0,0,0)`, 7-텐서 Parent-OFF 봉인, `AdamW lr=5e-3`, CPU FP64)를 **단 1바이트도 변경하지 마라**. W1을 재최적화하거나 주 평가 모델(`N1_Rev31_EBOF`)을 `G1Only`로 사후 교체하지 마라.
- **절대 금지**: 기존 Rev 2.1·Rev 3·Rev 3.1 W1 원본 및 실패 아카이브 변경 금지 · `B-008 HOLD` · `N2 HOLD_REDESIGN_REQUIRED` · `W3/W4 HOLD` · **독립 확증 시드(`CONFIRM_ROOTS`) 접근 금지** · 기존 합격 기준 완화 금지.
- **기준 문서 (GitHub `9terry-student/ProtoMind-Growth`, branch `research/protomind-next`)**:
  1. `docs/protomind-next/PM_ASTRA_NEXT_REV31_W1_REVIEW_AND_STAGE_B_CONTRACT_KO.md` — **Rev 3.1 W1 검토 및 Stage R3.1-B 단일 동결 계약 (필독)**
  2. 동결 Rev 3.1 구현 ZIP: Drive `ProtoMind_PM_ASTRA_NEXT_REV31_EBOF_IMPL.zip` (`3b8a46a2...`)
  3. Stage R3.1-B 사전 검증 번들: Drive `Stage_R3_1_B_Contract_and_Prereq_Validation/PROTOMIND_NEON_STAGE_R3_1_B_PREREQ_VALIDATION.zip` (`verify_r31b_prereqs.py` 및 원시 JSON)
  4. 동결 W1 Donor 체크포인트(재사용 전용, 재훈련 금지): Drive `Rev31_W1_Raw_Parts` (`dd27bb4b...`)

## 2. Stage R3.1-B 실행 전 필수 최소 수정 사항 (모델 무변경, 평가자/후처리만 수정!)
1. **W2 평가자 업그레이드 (`EVALUATOR_ONLY`, `worlds.py`)**:
   - Neon 사전 검증에서 기존 2,048-입자 RB-PF가 `272002`에서 MC RMS = `5.37e-4 > 5e-4`로 실패함이 확인되었다.
   - `worlds.py`의 `w2_target`을 **적응형 1D 중점 구적 필터(`G = 64` on $[o_t - 6\sigma, o_t + 6\sigma]$, `G = 128` 대조 RMS `< 1e-6`, 참조 구현: `verify_r31b_prereqs.py`)**로 교체하라.
   - W2 동역학, 시드, 궤적 `S/Q/A`, `train_streams`는 **비트 단위 불변**이어야 하며, 구적 필터 결과는 `EVALUATOR_ONLY`로 모델·옵티마이저에 절대 노출 금지.
2. **`postprocess.py` C6a 및 `C6_NovelFreq` 정합 수정**:
   - 구 `N1_Exact` 명칭을 Rev 3.1 Arm(`N1_Rev31_EBOF`, `N1_Rev31_EBOF_G1Only`, `N1_Rev31_MS`, `B006_Delta_NLL`)으로 수정하라.
   - `C6a (W1→W2 & W2→W1)`은 반드시 동결 $\theta$만 이전(`K0=None, S=0`, Gen 1 평가)하고 동일 시드 `Scratch`와 쌍대 비교하라.
   - `C6_NovelFreq`는 `W_IND` Gen 2 ($\omega\in[6.0, 7.5]$)를 신선한 Gen 1(`K0=None`)로 투입해 `W1-Donor`, `W2-Donor`, `Cold-Start Scratch` 각각에서 `MS(0)` vs `EBOF(3)` vs `G1Only(3)` vs 평가 전용 진단 `EBOF(10)`을 `All/In-Support/OOD` 3분할로 기록하라.

## 3. 단계별 실행 순서 및 게이트 분기 (자동 확장 금지!)

### 단계 B0: 평가자·게이트·Smoke 검증
- `PROTOMIND_NEON_STAGE_R3_1_B_PREREQ_VALIDATION.zip` 해시 확인 및 `worlds.py` 1D 중점 구적 필터의 8-root(`272001..272008`) `G=64 vs G=128` 오차 `< 1e-6`, RB-PF 일치 및 `train_streams` 누출 0을 재확인하라.
- 모델 코어 무변경 확인(FP64 게이트 재확인) 후 `SMOKE_ROOTS = [270001, 270002]`에서 `W2, W_IND, W_TABLE, W_NULL` 48-job CPU Smoke(클론 재개 RNG 일치, 원시 지표 재계산 일치)를 완료하라 (**Smoke 과학 결론 금지**).

### 단계 B1: `W2` 양성 게이트 샤드 DEV 실행 (`272001..272008`, 9 arms = 72 jobs, 3,317,760 transitions)
- 코드 셀 전용(마크다운 0) Kaggle 노트북으로 **W2 단독 샤드**를 실행하고 독립 감사하라 (`All/In-Support/OOD`, 실현 포크 MSE·비가역 하한·초과위험, 실측 wall-time·계산 원장, `Sham` + `Sham_OrthRot`, C1·C3·C4a·C4b·C5 기계 판정).
- **게이트 분기**:
  - **W2 통과(`SUPPORTED_W2_DEV_REV31`) 시**: 원시 결과와 감사를 Drive·GitHub에 보존한 뒤, **단계 B2 + B3**로 진행하라.
  - **W2 실패 시**: **즉시 중단(`W2_GATE_FAILED_HOLD_B2`)**하고 B2를 실행하지 마라. 실패 원시 아카이브·체크포인트·감사를 보존해 Neon에게 반환하라.

### 단계 B2 + B3 (B1 통과 후 실행): 비전이·안전성(`W_IND, W_TABLE, W_NULL`) + 전이(`C6a, C6_NovelFreq`)
- **B2**: `DEV_ROOTS_REV31 = [272001..272008]` × 3 families × 5 core arms (`N1_Rev31_EBOF`, `N1_Rev31_EBOF_G1Only`, `N1_Rev31_MS`, `N1_Rev31_EBOF_Blocked`, `N1_Rev31_MS_Blocked`) = **120 jobs (`5,529,600` transitions)**. (동결 W1 체크포인트의 `W_NULL` 제로샷 진단도 별도 표로 병기.)
- **B3**: 재훈련 0으로 동결 W1(`dd27bb4b...`) + B1 W2 체크포인트를 결합해 `C6a (W1↔W2)` 및 `C6_NovelFreq` 평가 원장을 생성·감사하라.
- 완료된 원시 ZIP(분할 포함 SHA-256 readback), 감사 패키지 및 계산 원장을 Google Drive와 GitHub `research/protomind-next`에 보존한 뒤 Neon에게 반환하라. (**독립 확증 시드 실행 절대 금지.**)
```
