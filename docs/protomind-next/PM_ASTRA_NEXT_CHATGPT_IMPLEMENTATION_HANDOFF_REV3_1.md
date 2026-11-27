# ChatGPT 후속 구현·검증 인계 프롬프트 (PM-ASTRA-NEXT — Rev 3.1 전향적 W1 게이트)

> 아래 점선 블록 전체를 후속 구현·감사 에이전트(ChatGPT)에 전달한다.
> 본 인계는 Research 004(`PROTOMIND_NEON_FOUNDATIONAL_RESEARCH_004_KO.md`)에서 규명된 **정리 1(합성 연산자 봉인의 스펙트럼 에일리어싱·경계 투영 폭주)** 및 **$2\times 2\times 2$ EBOF 재귀 매개 분해**를 반영하여, Rev 3 핵심 구조를 보존한 채 **Rev 3.1 단일 컴파일러 보정(`va = linspace(-1.00, 1.00, 16)`)을 신규 사전 동결 DEV 시드(`272001..272008`)에서 전향적 검증**하도록 지시한다.

---

```markdown
# 역할 및 구현 인계: PM-ASTRA-NEXT Rev 3.1 (전 정의역 나이퀴스트 봉인 + 전향적 DEV)

당신의 Rev 3 W1 독립 감사(`PM_ASTRA_NEXT_REV3_W1_DEV_AUDIT_KO.md`, commit `fcbedcb0`)와 143MB 원시 체크포인트를 바탕으로, 연구 책임자 Codex Neon이 독립 기초 연구 004(`diag06`~`diag08`)를 완료했다.

## 1. Research 004 핵심 규명 요약
- Rev 3 W1의 공식 판정 `W1_GATE_FAILED_HOLD_OTHER_SHARDS`는 그대로 보존한다 (사후 기준 완화·소급 통과 없음).
- C5 실패(`K2 vs K1: 6/8`, 실패 root `271006/271008`)의 주원인은 **정리 1(스펙트럼 에일리어싱 & 경계 투영 폭주)**이었다:
  - Gen 3 참 법칙의 99% 각주파수 대역폭은 최대 `21.99 rad`이나, 현 컴파일러(`va = linspace(-0.90, 0.90, 8)`)는 나이퀴스트 한계가 `12.22 rad`(에너지 `11.93%` 에일리어싱)이고 외곽 10% 행동 구간 $|a|\in(0.90, 1.00]$을 전혀 제약하지 않아, 심지어 **완벽한 오라클 참 $h_2$조차 동일 root `271006/271008`에서 `6/8`로 실패**했다.
  - 동일 동결 체크포인트에서 `va = linspace(-1.00, 1.00, 16)` ($\omega_{\text{Nyq}}=23.56\text{ rad}$)만 적용하면 재훈련 0으로 관측 8 roots (`8/8 All, 8/8 OOD`)뿐 아니라 **완전 미관측 신규 8 roots (`272001..272008`, 128개 신규 법칙)**에서도 `EBOF 8/8`, `MS 8/8`로 회복되었다.
- $2\times 2\times 2$ EBOF 요인 개입(`diag07`) 결과, EBOF의 Gen 2(`8/8`)·Gen 3(`7/8`) 개선은 **100% Gen 1의 실제 부분공간 회전(`9.92°`, 참 잔차 `-26.82%`)이 부모 연산자를 통해 재귀 매개된 효과**였으며, Gen 2/3 직접 적응은 소표본에서 미세 손실(`+0.0003~+0.0006`)을 냈다.

## 2. 불변 경계 및 기준 문서
- **불변 경계**: FKC · P01–P18 · `B-008 HOLD` · `N2 HOLD_REDESIGN_REQUIRED` · `W3/W4 HOLD` · 기존 Rev 2.1·Rev 3 원본/실패 아카이브 무변경 · **확인 시드 미접근** · 기존 C1–C5 통과 기준 완화 금지.
- **기준 문서 (GitHub `9terry-student/ProtoMind-Growth`, branch `research/protomind-next`)**:
  1. `docs/protomind-next/PROTOMIND_NEON_FOUNDATIONAL_RESEARCH_004_KO.md`
  2. `docs/protomind-next/PM_ASTRA_NEXT_REV3_1_SPEC_AND_CONTRACT_ADDENDUM_KO.md` (**Rev 3.1 보완 명세 & 전향적 신규 DEV 계약**)
  3. 선행 본체: `PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV3_EBOF.md` + `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV3.md`
  4. Drive `Research_004_Rev3_W1_C5_and_EBOF_Mediation/PROTOMIND_NEON_RESEARCH_004_DIAGNOSTICS_AND_REV31_GATE.zip` (`diag06`~`diag08` 코드 및 원시 JSON)

## 3. 단계별 수행 절차

### 단계 1: Rev 3.1 독립 참조 재확인 및 배치 구현
- Drive의 `PROTOMIND_NEON_RESEARCH_004_DIAGNOSTICS_AND_REV31_GATE.zip` 해시를 확인하고 `diag08_nyquist_theorem_and_prospective_roots.py`의 `part4_fp64_gates_rev31`을 독립 재확인하라.
- 기존 `pm_astra_next` Rev 3 구현에서 **오직 `va = torch.linspace(-1.0, 1.0, 16)` (128 카르테시안 프로브)** 및 세대별 `eb_schedule` 지원(`EBOF=(3,3,3)`, `EBOF_G1Only=(3,0,0)`, `MS=(0,0,0)`)만 최소 수정하여 `pm_astra_next_rev31`로 패키징하라 (파라미터 `1,785` 불변, 기존 Rev 3 소스 ZIP 무변경).
- 전 FP64 게이트(`G1–G7`, `G2B`, `G_EBOF_OCCAM`, 배치-비배치 패리티 `<= 1e-12`)를 통과하고 원시 JSON + SHA-256을 저장하라.

### 단계 2: CPU Smoke 및 전향적 신규 DEV W1 게이트 실행 (`Stage R3.1-A`)
- `SMOKE_ROOTS = [270001, 270002]`에서 클론 재개 RNG 일치 및 지표 재계산 일치를 검증하라 (**Smoke 과학 결론 금지**).
- Kaggle 노트북(코드 셀 전용, 마크다운 0)으로 **신규 사전 동결 시드 `DEV_ROOTS_REV31 = [272001..272008]`**에서 **W1 게이트 샤드 (`8 roots × 9 arms = 72 jobs`: `N1_Rev31_EBOF`, `N1_Rev31_EBOF_G1Only`, `N1_Rev31_MS`, `N1_Rev31_EBOF_Blocked`, `N1_Rev31_MS_Blocked`, `N1_Rev31_EBOF_Cut`, `N1_Rev31_EBOF_Compositional`, `B006_Delta_NLL`, `Copy_Init`)**를 실행하라 (`46,080 transitions/job`, `AdamW lr=5e-3`, CPU FP64).
- **필수 원장**: `All / In-Support / OOD` 3분할 지표, `teacher-sealed discrepancy`, `EBOF` vs `EBOF_G1Only` vs `MS` 실측 wall-time·연산량 원장, 및 `Sham_OrthRot` 보조 진단을 함께 기록하라.

### 단계 3: 게이트 감사, 보존 및 Neon 반환
- `DEV_ROOTS_REV31` 원시 결과를 독립 감사하고(기존 기준 100% 유지, 완화 금지), Drive(분할 포함 SHA-256 readback)와 GitHub `research/protomind-next`에 보존한 뒤 Neon에게 반환하라.
- **Stage R3.1-B (`W2, W_IND, W_TABLE, W_NULL, C6a, C6_NovelFreq`)는 W1 전향적 게이트 감사 완료 및 승인 전까지 실행하지 마라.**
```
