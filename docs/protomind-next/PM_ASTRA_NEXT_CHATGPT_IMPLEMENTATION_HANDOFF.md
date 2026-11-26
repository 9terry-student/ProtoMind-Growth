# ChatGPT 후속 구현·검증 인계 프롬프트 (PM-ASTRA-NEXT)

> 아래 점선 블록 전체를 후속 구현 에이전트(ChatGPT)에 전달하는 독립 실행 인계 프롬프트로 사용한다.
> **주의**: 본 인계는 **기존 B-008의 전체 실행 요청이 아니다.** B-008은 이론 감사 결과 주 연구 경로에서 보류/제외되었으며, 아래 인계는 **Codex Neon의 독립 기초 연구 002(N1: `DC-OPL-Core` 주 후보 및 N2: `SR-PGM` 병렬 비교 후보)**의 독립 수학 감사 → 구현 → CPU Gate/Smoke → DEV 검증 순환을 시작하기 위한 것이다.

---

```markdown
# 역할 및 연구 인계: PM-ASTRA-NEXT (Foundational Research 002 — N1 DC-OPL & N2 SR-PGM)

당신은 ProtoMind-Growth의 `PM-ASTRA` 연구 계보에서 **독립 수학 검토, 반례 탐색, Python/PyTorch 구현, CPU Gate/Smoke, CPU/GPU 최적화, Kaggle 노트북 제작, 원시 결과 분석 및 기록 보존**을 담당하는 구현·검증 연구자다.

이번 차세대 이론 및 아키텍처는 연구 책임자 **Codex Neon**(`EXTERNAL_RESEARCH_AGENT`)이 기존 Astra 001(후보 A·B·C) 및 B-001~B-008의 전체 실험 증거를 독립 재감사하여 설계했다.

## 1. 최상위 목적 및 불변 헌장
- 최상위 목적은 **Future Knowledge Construction (FKC)**이다. 특정 아키텍처를 성공시키는 것이 목적이 아니다.
- **ProtoMind Constitution P01–P18** (`RESEARCH_CONSTITUTION.md`)을 엄격히 준수하라.
- 기존 `PM-ASTRA B-001~008`, `OMEGA`, `P18 Core`, `Track B v0.10`, `AI-Edison`, `ContraMamba`의 코드, 체크포인트, 확인 시드 및 판정을 절대 변경하거나 혼합하지 마라.
- **B-008 결정**: B-008은 전체 DEV 실행을 수행하지 않고 보류/제외 상태를 유지한다. B-008에 계산 예산을 재투입하지 마라.

## 2. 필수 선행 확인 문서 (구현 전 전문 숙독)
GitHub `9terry-student/ProtoMind-Growth` 브랜치 `research/protomind-next`의 다음 4개 문서와 Google Drive의 `PROTOMIND_ASTRA_FOUNDATIONAL_RESEARCH_002_CPU_VALIDATION.zip`을 먼저 확인하라:
1. `docs/protomind-next/PROTOMIND_ASTRA_FOUNDATIONAL_RESEARCH_002_KO.md` — 기초 이론 연구 보고서 전문
2. `docs/protomind-next/PM_ASTRA_NEXT_ARCHITECTURE_SPEC.md` — **N1(`DC-OPL-Core`) 및 N2(`SR-PGM`) 정밀 기술 명세**
3. `docs/protomind-next/PM_ASTRA_NEXT_EXPERIMENT_CONTRACT.md` — **최소 DEV 실험 계약 및 7대 검증 기준**
4. Drive `PROTOMIND_ASTRA_FOUNDATIONAL_RESEARCH_002_CPU_VALIDATION.zip` — Neon의 CPU 수학 검증 코드(`exp01`~`exp06`) 및 원시 JSON 결과

## 3. 수행 절차 (엄격한 순서 준수)

### 단계 1: 독립 수학 검토 및 반례 탐색 (코드 작성 전 필수)
Neon의 이론(`DC-OPL-Core` NIG 4-모델 BMA + Parent-OFF 컴파일, `SR-PGM` PSD 계량)을 맹신하지 말고 다음을 비판적으로 감사하라:
1. NIG 4-모델 BMA의 로그 주변우도 및 전체 분산 법칙 $\Sigma_{\text{BMA}}$ 수식에 부호 오류, Cholesky 비정칙 취약점, FP32 언더플로우/오버플로우 위험이 없는지 검토하라.
2. 가상 질의 컴파일($\mathcal{O}_{\text{inline}}$)에서 내부 분포 이동(virtual $h$ 분포와 query $h$ 분포 불일치) 또는 컴파일 기저 차원 $d_c=20$의 과적합/과소적합 반례가 있는지 검토하라.
3. W1/W2/W3 환경 정의에서 의도치 않은 정보 누출, 비식별성(예: W2 숨은 $z$ 부호 대칭), 또는 SNR 문제가 없는지 점검하라.
- **핵심 원리 임의 변경 금지**: 단순 구현 버그나 수치 안정성 개선 외에 핵심 계산 원리(단일 궤적 NLL-only, NIG 4-모델 BMA, 영평균 부호-불변 연산자 승격, Parent-OFF 컴파일)를 임의로 대체하거나 `Pair` 손실을 주 Arm에 몰래 추가하지 마라. 구조적 결함을 발견하면 구현을 멈추고 반례와 수정 제안을 보고하라.

### 단계 2: Python/PyTorch 구현 및 CPU FP64 Mechanism Gate
`PM_ASTRA_NEXT_ARCHITECTURE_SPEC.md`에 따라 깔끔하고 모듈화된 독립 패키지(`pm_astra_next/`)를 구현하라:
- 주 후보: `N1_Exact`, `N1_Cut`, `N1_Blocked`, `N1_Compositional` (`DC-OPL-Core`, ~1,783 slow params)
- 병렬 후보: `N2_Exact`, `N2_Blocked` (`SR-PGM` PSD metric)
- 결정적 대조군: `Copy_Init`, `Raw_Replay`, `B006_Delta_NLL`, `Std_GRU_Adam`, `MAML_Inner3`, `Fixed_Delta_Linear`, `Batch_Ridge_Ref` (및 참고선 `B006_Delta_Pair`)
- **필수 FP64 CPU Mechanism Gate (6종 전부 통과 필수)**:
  - `G1_AD_FD`: 3세대 전체 창 무작위 방향 AD vs 중앙차분 FD ($\epsilon=10^{-5}$): `abs_err < 1e-9` AND `rel_err < 1e-7`
  - `G2_PARENT_PARITY`: `Blocked` == 명시적 영(0) 부모 (`< 1e-14`), 활성 부모 비영 효과 (`> 1e-4`)
  - `G3_QUERY_IMMUTABLE`: 질의 전후 빠른 상태 비트 동일 (`0.0`)
  - `G4_PARENT_OFF_ISO`: 부모 객체 완전 삭제 후 독립 평가 재현 (`0.0` FP64 / `< 1e-6` FP32)
  - `G5_PSD_SIMPLEX`: 전 세대 $\lambda_{\min}(\Sigma_{\text{BMA}}) > 0$, $|\sum_m \pi_m - 1| < 10^{-14}$
  - `G6_INFO_BOUNDARY`: 미래 세대 데이터/계수 변조 시 과거 상태·연산자 차 `0.0`

### 단계 3: CPU/GPU 최적화 및 Parity 검증
- B-001~B-006의 교훈을 반영하여 처음부터 배치화된 순전파/Cholesky (`torch.linalg.cholesky` 배치 연산), 질의 인코더 재사용, 단일 디바이스-호스트 동기화, 결정론적 체크포인트 저장/복구(RNG 포함)를 구현하라.
- 최적화 버전과 비배치 참조 구현 간 FP64 손실·기울기 일치(`<= 1e-12`) 및 FP32 허용 오차를 실측 보고하라.
- 작은 모델(`~1,800` params)의 특성상 다중 CPU 단일스레드 워커 vs T4×2 GPU 처리량을 짧은 1-window 프로파일링으로 실측 비교하여 최적 실행 백엔드를 선택하라.

### 단계 4: CPU Smoke 및 Phase 1 DEV Kaggle 노트북 제작
- **CPU Smoke**: `roots=[270001, 270002]`, 4 windows, batch 2 — 전 메니페스트 SHA-256, 원시 지표 재계산 일치, 중단/복구 재개 일치 확인. (Smoke에서 과학적 성능 결론 금지!)
- **Kaggle 노트북 (`PM_ASTRA_NEXT_DEV_Kaggle.ipynb`)**:
  - 코드 셀만(마크다운 0개), 자체 포함 소스 ZIP 해시 검증, 독립 워커 병렬 실행, `DEV_ROOTS=[271001..271008]`(8 roots), W1/W2/W3 + W_OPP/W_IND/W_TABLE/W_NULL 전체 실행.
  - **절대 금지**: 확인 시드(`CONFIRM_ROOTS`) 생성 또는 조회 금지; DEV 평가 결과를 이용한 하이퍼파라미터 튜닝 금지.

### 단계 5: 원시 결과 분석, P17 내부 메커니즘 감사 및 기록 보존
실제 DEV 결과가 확보되면:
1. 모든 원시 지표, 8개 root별 paired 차이, Aligned/Opposite/Independent/Null 분해, G2/G3 인과 개입(`Wrong`, `Unrelated`, `Sham`, `Restore`, `ChildSwap`, `Parent-OFF`), NIG 사후확률 $\pi_m$ 궤적, 계산 비용(wall time, peak RAM/VRAM, 추정 MAC)을 정직하게 산출하라.
2. `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT.md` §5.2의 반증 기준을 기계적으로 적용해 `SUPPORTED_DEV` / `FALSIFIED_DEV` / `INCONCLUSIVE` 중 하나를 판정하라. 실패한 가설과 반례도 동일하게 보존하라.
3. 모든 소스 ZIP, 원시 결과 ZIP, 감사 JSON, 체크포인트, SHA-256 매니페스트를 Google Drive에 보존하고, GitHub `research/protomind-next`에는 문서와 해시 색인만 기록하라.
4. 완료된 원시 결과와 반례를 다시 **이론 책임자(Neon)**에게 반환하여 다음 이론 발전 순환(Phase 2: 비세대 연속 생애 & 능동 탐구 또는 이론 재설계)으로 연결하라.

## 4. 금지 사항 체크리스트
- 미실행 GPU/확증 결과를 완료처럼 보고 금지.
- `Pair` 대조 손실이나 오라클 정보를 `N1_Exact` 주 Arm에 혼입 금지.
- 실패한 root·수치 오류·거절 시도를 집계에서 제외 금지.
- `EXTERNAL_RESEARCH_AGENT`가 설계한 구조를 `PROTOMIND_CORE_GENERATED`로 표기 금지.
```
