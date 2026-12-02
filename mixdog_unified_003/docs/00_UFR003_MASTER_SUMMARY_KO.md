# UFR-003 (NOUS-RKC) 마스터 요약

## 질문

따로 검증했던 메커니즘(표현 형성, 결손 판정, 학습기 구성, 협력, 재귀적 재사용, 반증 수정)이 하나의 실제 실행 경로에서 순환하는가? 구성된 지식이 이후 학습을 실제로 바꾸는가?

## 결론

- 원설계(RUN-A)의 통합 루프는 학습기를 한 번도 만들지 못했다.
  - 원인 하나는 결손 게이트의 증인 함수군이 `(|c1|−m)c2`류 법칙과 직교한다는 것이다(P1, 증명).
  - 다른 원인은 분산 기준 상태가 예측 정보를 버린 것이다.
- 원인별로 재설계한 Phase B에서는 통합 Core가 형성된 상태로부터 비선형 학습기를 실제로 구성하고, 인증·채택해 라이브러리에 넣는다(23/24, 같은 상태 선형 대비 −61%).
- 그러나 설계된 재귀 연쇄의 첫 고리는 거의 생기지 않았다(2/24). 원인은 **잔차 단편화**(P7)다. 이 세계에는 시대마다 새 선형 nuisance가 있고, 법칙이 부호 대칭 상태에서 홀함수다. 이 조건에서 잔차로 배운 지식은 개념 전체가 아니라 선형 게이지가 빠진 조각으로 저장된다. 그리고 순수 원자 축 후보로는 그 조각을 뒤 시대에서 개념으로 복원할 수 없다. 원자 교체 개입(n=10, 비보고)이 이 원인을 뒷받침한다.
- 지식 재사용의 순효과는 양(+)이지만 작다. 5개 시대 평균 MSE의 상대 변화는 −9.0%이며(시대 1은 두 팔이 같다), 사전등록 기준 −15%의 효과 크기는 입증되지 않았다.

## 단계

| 단계 | 내용 | 코드 / 시드 | 판정 |
|---|---|---|---|
| RUN-A | 원설계 U3-H1..H10, 감사 근거 사전 수정(D-005) | `1ece850` / 999001–999474 | SUPPORTED 6/10 (H1, H3, H4, H5, H6, H7). 통합 루프 승격 0 |
| Phase B | 원인별 재설계(D-006), 사전 감사 반영(D-007), U3B-H1..H13 | `b1dd12c` / 999601–999774 | SUPPORTED 3/13 (H6, H11, H12) |
| G-MIXDOG-04 | 신경 경로 | 미실행 | 승인 요청 안 함, 재설계 필요(docs/05) |

판정 수치는 `records/HYPOTHESES_AND_VERDICTS.md`, Phase B 감사와 메커니즘은 `docs/04_PHASE_B_RESULTS_AND_AUDIT_KO.md`에 있다.

## 원리와 반례 (docs/02)

| ID | 내용 | 상태 |
|---|---|---|
| P1 | 짝함수 g에 대해 `(g(c1)−m)c2`는 차수 2 이하 다항식과 직교하고, PHD 행렬은 0 | 증명 |
| P2 | 탐지-구성 일치: 구성 함수군 자체로 생성-후-인증 | 설계 원리 |
| P3 | 선형-가우시안 EIG 탐욕 설계는 관측과 무관(open-loop) | 기존 결과 적용, 증명 |
| P5 | Bonferroni 라이브러리 비용은 표본 수 기준 O(log K). 시대 5 원인 귀속은 철회 | 정정 |
| P6 | 기존 지식 대비 중첩 인증(결합 적합 대 nuisance 단독, 표본 외) | e-value 보장은 근사(점 귀무에서만 정확) |
| P7 | 잔차 단편화와 선형 게이지: 7a 식별 불가, 7b 독립 가우시안에서 선형 몫 2/π, 7c 순수 원자 축 후보의 표현 필요충분조건 | 조건부 명제, 증명, 상관·개입 증거 |
| U3B-C1..C12 | C1 증인 맹점, C2 분산 PCA 상태, C3 open-loop EIG, C4 "앙상블보다 약함" 격리, C5 보정 버전 때문에 독성 claim 미격리, C6 G-04 원시 입력 복원, C7 검정력 부족, C8 잔차 단편화, C9 방향 발견 실패, C10 최대 e 선택, C11 랭크 선택, C12 이진 결과 해상도 | 반례 목록 |

## 반증되거나 입증되지 않은 가설

- **RUN-A**: H2(범위 안정 스펙트럼 수송, 실패 입증), H8(DAG 귀속, 무작위·수동 대비 차이 미입증), H9·H10(통합 루프 승격 0).
- **Phase B 실패 입증**: H1·H2(예측 상태 랭크가 과제 정보를 버림), H4·H5(16D·n=160에서 방향 발견 실패. abs·sin 법칙에서는 참 방향을 주면 함수군과 인증이 작동하고, hinge에서는 D_cal만 쓴 EFU가 cal+val로 적합한 RFM에 짐. 표본 수와 함수군 효과는 미분리).
- **Phase B 혼합**: H7·H8(시대 2 연쇄·효과는 실패 입증, 시대 3은 증거 부족).
- **Phase B 증거 부족**: H3, H9, H10(시대 5), H13.
- **약한 시험**: H11(비교군 거의 빈 문법 Core), H12(open-loop).

## 권한과 비용

- 신규 gradient optimizer step 0. G-MIXDOG-01/02/03은 영구 잠금이다.
- G-MIXDOG-04는 `NOT_SUBMITTED_REDESIGN_REQUIRED` 상태로 잠겨 있다(`check-lock` LOCK_VERIFIED, dry-run `lock_blocked=True`). 기존 예산은 승계하지 않았다.
- 이번 범위에서 G-04(또는 G-04R) 실행 제안은 내지 않는다. 이유는 두 가지다(docs/05 §6).
  - Phase B 증거는 학습형 인코더의 필요성을 보여주지 않는다(비선형 상태는 시험하지 않음).
  - 상태 격차의 대부분은 랭크 선택이라는 더 단순한 원인으로 설명되므로(나머지는 미규명), 비경사 대안을 먼저 시험해야 한다.
- 유료 API와 과금은 쓰지 않았다.
- CPU는 `records/CPU_GPU_LEDGER.md`가 권위 있는 출처다. 측정 누계 0.182860 CPU-h, 감사·검토 프로브 등을 포함한 상한 ≤ 0.38 CPU-h, GPU 0.

## 자산

| 종류 | 위치 |
|---|---|
| 코드·문서·기록 | GitHub `9terry-student/ProtoMind-Growth`, 브랜치 `research/nous-jepa-mixdog-unified-003`, 패키지 `mixdog_unified_003/` |
| 결과 | `records/UFR003_NONGRAD_RESULTS.json`(RUN-A), `records/UFR003_PHASE_B_RESULTS.json`(Phase B) |
| 상태·인계 | `records/EXECUTION_STATE.json`(권위), `records/RESUME_HANDOFF.md` |
| 설계·실패·시드·경사·비용 | `records/DESIGN_LOG.md`, `FAILURE_AND_COST_LOG.md`, `SEED_REGISTRY.json`, `GRADIENT_REGISTRATION.json`, `CPU_GPU_LEDGER.md` |
| 무결성 | `records/SHA256SUMS.txt`(패키지 파일의 git blob 해시, LF). 자기 자신과 계속 갱신되는 상태 기록 `EXECUTION_STATE.json`, `RESUME_HANDOFF.md`는 제외 |
| Drive | `Claude outputs/MIXDOG/UNIFIED_FOUNDATIONAL_RESEARCH_003/` 아래 `INTERIM_SNAPSHOTS/`(중간)와 `FINAL/`(최종) |

## 문서

- `docs/01_RESUMPTION_AND_RUN_A_DIAGNOSIS_KO.md`: 재개 점검과 RUN-A 원인 진단
- `docs/02_UFR003_MATH_COUNTEREXAMPLES_AND_PRINCIPLES_KO.md`: 정의, 가정, 명제·증명, 반례, 미해결 문제
- `docs/03_NOUS_RKC_ARCHITECTURE_KO.md`: Phase B 실행 경로, 출처 분류, 성취 수준
- `docs/04_PHASE_B_RESULTS_AND_AUDIT_KO.md`: Phase B 결과, 사후 독립 감사, 다음 연구 후보
- `docs/05_G_MIXDOG_04_ASSESSMENT_AND_REDESIGN_KO.md`: G-04 평가, G-04R 요구사항, Phase B 증거
