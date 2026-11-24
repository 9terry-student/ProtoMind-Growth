# H-B-INQUIRY-017 개발 계약

2026-11-25 KST · Continual Concept Accumulation, Revision & Cross-World Compositional Transfer

## 1. 핵심 가설과 사전 감사

015·016의 7대 독립 감사 항목은 [PRIOR_AUDIT_015_016_KO.md](PRIOR_AUDIT_015_016_KO.md)에 보존했다.

**한 번만 Cold-Start로 초기화된 Core가 4단계 연속 경험에서 획득한 개념·파생 개념·관계·유효 범위·반례를 실제 읽고 쓰는 `KnowledgeStore`에 보존·수정·재사용하면, 매 단계 초기화(`RESET`), 일반 모수 지속 학습(`WEIGHT_CARRY`), 원시 경험 재생(`REPLAY_MEMORY`), 강한 원시 지속 학습(`STRONG_CONTINUAL_RAW`)보다 후속 단계를 적은 경험으로 설명하고, 망각 없이 이전 관계를 재호출하며, 공통 관계가 없는 독립·IID 세계에서는 부정적 전이와 거짓 통합을 억제할 수 있는가?**

- **단계 경계 가시성 명시 (`KNOWN_PHASE_BOUNDARY`)**: Core는 각 단계 시작·종료 경계를 알림받는다. 경계 비공개 자율 변화 감지는 별도 문제이며 본 실험에서 주장하지 않는다.
- **오라클 정렬 금지**: `sensor_remapped` 등 모든 환경에서 숨은 센서·행동·개념 대응 정답은 Core에 절대 제공하지 않는다.

## 2. 4단계 연속 세계 16개 (8가족 × 2독립 세계, 64단계 전이, 128대상)

추정의 독립 단위는 세계(16개)다. 각 세계는 영구 봉인 판넬(`world.sealed`, 20문맥)을 전 4단계에서 완전 격리한다.

1. `persistent_shared` (`di17-p01..02`): P1 원천 개념·기초 대상 → P2 미경험 조합 격리 가법 관계(파생 개념 `d2` 승격) → P3 부분 예외 개정 → P4 파생 개념 `d2` 기반 고차 조합 + P1 복귀.
2. `partial_shared` (`di17-s01..02`): 일부 개념만 공유 + P3 원천 변경·과거 유지 혼합 + P4 1개념+독립센서.
3. `sensor_remapped` (`di17-m01..02`): P2 센서/원천 역할 스왑, P3 대상 행동 스왑, P4 재매핑 조합(오라클 정렬 0).
4. `compositional_expansion` (`di17-c01..02`): P1 기초 개념 → P2 파생 개념 `d2`(미경험 조합 격리) → P3 `d2 XOR b5` 계층 조합 → P4 `d2 + c0 + b5` 2차 외삽.
5. `recurring_exceptions` (`di17-e01..02`): P1 전역 법칙 → P2 2비트 결합 예외(반례·범위 기록) → P3 새 기반 + 동일 예외 경계 재발 → P4 P1 복귀 + 동일 예외 및 전역 반전.
6. `disappear_reappear` (`di17-d01..02`): P1 법칙 `T1` → P2 중간 법칙 `T2` → P3 독립 원시 법칙 `T3`(망각 압력) → P4 **`T1` 재등장**(장기 보존·재호출 검증).
7. `independent_no_common` (`di17-i01..02`): P2–P4 매 단계 이전 개념과 무관한 독립 원시 센서 법칙(부정적 전이·거짓 통합 거부).
8. `shift_to_iid_null` (`di17-n01..02`): P1–P2 학습 가능 → P3–P4 순수 `Bernoulli(0.5)` IID Null(거짓 통합 억제 + P1–P2 보존).

## 3. 지속 지식 저장소(`KnowledgeStore`) 및 9개 인과 대조군

- `KnowledgeStore`는 개념 ID·버전·결정 DAG·64비트 기능 동치 서명(중복 탐지)·계보·파생 개념 승격, 관계·범위·증거·상태(`ACTIVE`/`ARCHIVED`/`REVISED`/`FAILED_ARCHIVED`/`RECALLED`), **런타임 조회 가능한 반례 기억(`failures` → 후속 예외 경계 우선 제안 및 반복 실패 억제)**, 체크포인트 JSON 직렬화/복원, 압축 저장 바이트 대 원시 경험 바이트 분리를 구현한다.
- **실험 A (동일 경험 4단계 종단 재생, 9정책)**: `CONTINUAL_FULL`, `RESET`, `WEIGHT_CARRY`, `REPLAY_MEMORY`, `NO_FAILURE_MEMORY`, `NO_SCOPE_MEMORY`, `NO_COMPOSITION`, `STALE_CARRY`, `STRONG_CONTINUAL_RAW`.
- **실험 B (온라인 탐구, `CONTINUAL_FULL` 저장소 고정, 3정책)**: `ONLINE_RANDOM`, `ONLINE_GENERAL_ACTIVE`, `ONLINE_JSD`.

## 4. 사전 판정 기준 (실험 A 기준, 사후 변경 금지)

- **L1 (구조적 전이 6가족 12세계, P2–P4)**: `CONTINUAL_FULL`이 누적 경로 로그 손실 및 최종 로그 손실·Brier 모두에서 `RESET`(로그 손실 `>= 0.04`), `WEIGHT_CARRY`·`REPLAY_MEMORY`·`STRONG_CONTINUAL_RAW`(각 `>= 0.05`)을 개선.
- **L2 (인과 절제 4축)**:
  - `persistent_shared` + `compositional_expansion` P2–P4에서 `NO_COMPOSITION` 대비 `>= 0.04` 개선 및 미경험 조합 외삽에서 `RESET` 우세.
  - `recurring_exceptions` P3–P4 누적 경로 로그 손실에서 `NO_FAILURE_MEMORY`와 `NO_SCOPE_MEMORY`를 모두 앞섬.
  - `disappear_reappear` P4 재등장 단계에서 `RESET`과 `WEIGHT_CARRY`를 각 `>= 0.05` 개선.
  - 비정체 4가족(`disappear_reappear`+`recurring_exceptions`+`independent_no_common`+`shift_to_iid_null`)에서 `STALE_CARRY` 대비 `>= 0.15` 개선.
- **L3 (망각 방지·인과적 개념 제거·중복률)**: P4 종료 시 P1 소급 보존 로그 손실 열화 `<= +0.01`; 재사용/파생 개념 제거 시 P2–P4 봉인 로그 손실 악화 `>= +0.05`; 활성 개념 레지스트리 기능 중복률 `= 0.0`.
- **L4 (부정적 전이 및 거짓 통합 거부)**: `independent_no_common` P2–P4에서 `RESET` 대비 악화 `<= +0.02` 및 `STALE_CARRY` 대비 `>= 0.25` 개선; `shift_to_iid_null` P3–P4에서 고정 0.5(`0.6931`) 초과 `<= +0.025`, `STALE_CARRY` 대비 `>= 0.20` 개선, 비-NULL 지배 `<= 1/8`.
- 하나라도 미달 시 `DEVELOPMENT_INCONCLUSIVE` 보존. 공식 확인 시드 추출·실행 0건.
