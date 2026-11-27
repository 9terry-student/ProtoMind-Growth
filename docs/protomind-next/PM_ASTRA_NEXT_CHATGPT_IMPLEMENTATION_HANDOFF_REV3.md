# ChatGPT 후속 구현·검증 인계 프롬프트 (PM-ASTRA-NEXT — Rev 3 EBOF / DC-OPL-v3)

> 아래 점선 블록 전체를 후속 구현·감사 에이전트(ChatGPT)에 전달한다.
> 본 인계는 W1 실패 원인에 대한 Neon의 독립 기초 연구 003(`PROTOMIND_NEON_FOUNDATIONAL_RESEARCH_003_KO.md`, `diag01`~`diag05`) 결과를 반영하여, **Rev 3 `EBOF / DC-OPL-v3`의 독립 수학 감사 → 구현 → 전체 FP64 게이트 → CPU Smoke → W1 게이트 샤드 DEV**를 수행하도록 지시한다.

---

```markdown
# 역할 및 구현 인계: PM-ASTRA-NEXT Rev 3 (EBOF / DC-OPL-v3)

당신의 W1 독립 감사(`PM_ASTRA_NEXT_REV21_W1_DEV_CANDIDATE_AUDIT_KO.md`, commit `c94bae9d`)와 172MB 원시 아카이브를 바탕으로, 연구 책임자 Codex Neon이 독립 기초 연구 003(`diag01`~`diag05`)을 완료했다.

## 1. W1 실패 원인 독립 규명 결과 (요약)
- 당신의 Rev 2.1 구현은 명세에 충실했으며 버그가 아니었다.
- W1 실패는 (1) 2층 Xavier `tanh` 초기화의 스펙트럼 붕괴(유효 랭크 `1.24`, $\sigma_3=0.008$, NIG 사전 99.89% 소거, 필요 노름 `19.54`)와 (2) 훈련 질의 50% OOD 스텝의 10.9배 반대 부호 반행동 그래디언트 트랩이 결합해 발생한 구조적 현상이었다.
- 동일 80윈도우(46,080전이)·동일 50% OOD 계약 하에서 다중스케일 비붕괴 `tanh` 초기화(`sin` 0, Pair 0)만 적용해도 W1 C1(`0.021/0.081/0.248`), C4b(`0.0153 vs 0.119`), C5(`0.0325 vs Swap 0.1096`)가 역전되었고, 나아가 경험의 NIG 주변우도(Type-II Empirical Bayes)로 기저 자체를 자율 형성하는 **EBOF (`DCOPLCoreNIG_Rev3_EBOF`)**가 FP64 게이트(`G1=3.17e-11, G2=1.16e-16, G2B=2.94e-16, G4=0, G6=0, rank=1.82`)를 통과했다.
- 반면 `N2 (SRPGMCore_Rev2)`는 W3 선택 진단(`Exp 3C`)에서도 `N2_Blocked`를 상회하지 못했으므로 **`HOLD_REDESIGN_REQUIRED`**로 보류한다.

## 2. 불변 경계 및 필수 기준 문서
- **불변 원칙**: FKC · ProtoMind Constitution P01–P18 · `B-008 HOLD` · `N2 HOLD` · 확인 시드 미접근 · 사후 성공 기준 완화 절대 금지.
- **기존 자료 무변경**: Rev 2·2.1 원본 문서, 구현 ZIP, W1 실패 원시 아카이브 및 감사 보고서를 절대 덮어쓰거나 삭제하지 마라.
- **Rev 3 기준 문서 (GitHub `9terry-student/ProtoMind-Growth`, branch `research/protomind-next`)**:
  1. `docs/protomind-next/PROTOMIND_NEON_FOUNDATIONAL_RESEARCH_003_KO.md` — W1 실패 정량 분해 및 연구 결정
  2. `docs/protomind-next/PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV3_EBOF.md` — **`DCOPLCoreNIG_Rev3_EBOF` (`1,785` params) 동결 명세 및 게이트**
  3. `docs/protomind-next/PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV3.md` — **Rev 3 단일 동결 실험 계약 (W1 게이트 샤드 우선 실행)**
  4. Drive `Research_003_W1_Analysis_and_Rev3_EBOF/PROTOMIND_NEON_RESEARCH_003_DIAGNOSTICS_AND_REV3_GATE.zip` — `diag01`~`diag05` 원본 코드 및 원시 JSON

## 3. 단계별 수행 절차

### 단계 1: Rev 3 독립 수학·참조 재감사 (필수 선행)
- Drive의 `PROTOMIND_NEON_RESEARCH_003_DIAGNOSTICS_AND_REV3_GATE.zip` 해시를 확인하고, `diag05_rev3_80win_and_ebof_fp64_gate.py`를 독립 재실행하여 `DCOPLCoreNIG_Rev3_EBOF`의 수학적 일관성(특히 내부 루프 `K_eb=3` Evidence Ascent의 `G1/G2/G2B/G4/G6/G7` 및 `W_NULL` 자동 오컴 안전성)에 신규 반례가 없는지 점검하라.
- 신규 구조 결함이 발견되면 즉시 `HOLD` 보고하고, 결함이 없으면 단계 2로 진행하라.

### 단계 2: 배치화 `pm_astra_next_rev3` 구현 및 전체 FP64 게이트 (`G1–G7`, `G2B`, `G_EBOF_OCCAM`)
- `DCOPLCoreNIG_Rev3_EBOF` (`eb_steps=3`, `1,785` params)와 `DCOPLCoreNIG_Rev3_MS` (`eb_steps=0`, `1,783` params)를 단일 배치 코어로 구현하라 (`sin` 등 도메인 수식 주입 절대 금지 — 순수 `tanh` 잔차 구조만 허용).
- 비배치 참조 구현 대비 손실·그래디언트 FP64 패리티 `<= 1e-12`, 전 게이트 통과 원시 JSON 및 SHA-256을 저장하라.
- **중요**: `All / In-Support / OOD` 3분할 원장을 기본 평가 스키마에 포함하되, 주 Pass/Fail 판정은 반드시 **All 통합 기준(기존 Rev 2.1 기준 그대로, 완화 금지)**으로 수행하라.

### 단계 3: CPU Smoke 및 W1 게이트 샤드 DEV 실행 (`Stage R3-2`)
- `SMOKE_ROOTS = [270001, 270002]` (`W1, W2`, `4 windows × batch 2`)에서 클론 재개 RNG 일치와 원시 지표 재계산 일치를 검증하라 (**Smoke 과학 결론 금지**).
- Kaggle 노트북(코드 셀 전용, 마크다운 0)으로 **W1 게이트 샤드 (`DEV_ROOTS = 271001..271008`, `9 arms = 72 jobs`, `80 windows × batch 4 × 3 gens × (24+24) = 46,080 transitions/job`, `AdamW lr=5e-3`)**만 우선 실행하라.
- **게이트 분기**:
  - W1 게이트 샤드가 `C1, C3, C4a, C4b, C5`를 모두 충족하면, 이어서 `Stage R3-3` (`W2`, `W_IND`, `W_TABLE`, `W_NULL`, `C6a`, `C6_NovelFreq`)로 확장할 준비를 보고하라.
  - W1 게이트 샤드가 하나라도 실패하면 나머지 샤드를 실행하지 말고 즉시 원시 결과·체크포인트·감사를 보존하여 Neon에게 반환하라.

### 단계 4: 보존 및 반환 규약
- 모든 소스 ZIP, 게이트/Smoke/DEV 원시 결과, 체크포인트 및 SHA-256 매니페스트를 Google Drive에 보존(readback 검증 포함)하고, GitHub `research/protomind-next`에 독립 감사 보고서를 커밋한 뒤 Neon에게 반환하라.
```
