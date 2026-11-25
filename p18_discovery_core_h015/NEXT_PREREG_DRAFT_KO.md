# ProtoMind-Growth — P18 H016 후보 사전등록 초안
# (DRAFT / UNAPPROVED / NOT_EXECUTED)

> **경고:** 본 문서는 H015의 반증 결과에 기반한 **미승인 연구 초안(`DRAFT / UNAPPROVED / NOT_EXECUTED`)**이다. 별도의 명시적 연구 승인 없이는 어떠한 H016 코드 작성, 시드 할당, 실험 실행도 수행하지 않는다.

---

## 1. H015 반증이 남긴 정확한 과학적 문제

H015(`H-P18-H015-LATENT-STATE-AND-TEMPORAL-DISCOVERY`)는 다음 세 가지를 결정적으로 드러냈다.

1. **표준 `SMALL_GRU` 충분성 (`H15-C` 지지):** 현 `DISCOVERY_CORE`는 `T2`–`T5`와 `T7` 교차 세계 전이 모두에서 핸디캡 없는 `SMALL_GRU`를 이기지 못했고, `0.50s` 동일 CPU 상한에서 오히려 뒤처졌다.
2. **`UNIFORM_COVERAGE_SEQ` 우월성 (`H15-D`, `H15-E` 반례):** 시간적 연속 궤적 탐구와 보조 경계 탐구 모두에서 단순 균일 다양성 전략이 복잡한 실패-경쟁·불확실성·경계 집중 능동 탐구를 이겼다.
3. **`T6` 비식별 상태 함정 (`H15-F` 반례):** `DISCOVERY_CORE`(`0.1971`, `3/5` 거짓 메모리)와 `SMALL_GRU`(`0.2520`)가 모두 에피소드 단위 비식별 교란(`T6`)의 허위 자기상관에 속아 `ADAPTIVE_HISTORY`(`0.0393`)에 크게 패배했다.

따라서 H016에서 **또다시 기존 Core의 게이트·탐구 점수·임계값을 미세조정하는 것은 과학적으로 무의미**하다. H016이 승인된다면, **"표준 `SMALL_GRU` + `UNIFORM_COVERAGE_SEQ`가 구조적으로 실패하는 정확한 경계 조건"**을 겨냥하는 완전히 새로운 질문으로 전환해야 한다.

---

## 2. H016 후보 연구 질문 (2개 중 택1 또는 순차 검증)

### 후보 축 A: 교차-에피소드 식별가능성 검증(Cross-Episode Identifiability)과 비식별 상태 억제
- **질문:** `SMALL_GRU`를 포함한 일반 순차 학습기가 `T6` 같은 비식별 교란/허위 자기상관 환경에서 붕괴할 때, **행동 개입 불변성(interventional invariance) 또는 교차-에피소드 예측 분산 분해**에 기반한 Cold-Start 식별 게이트가 `T2`–`T5`의 잠재 상태 성능을 잃지 않으면서 `T1`과 `T6` 모두에서 거짓 메모리를 억제할 수 있는가?
- **핵심 기준선:** `SMALL_GRU`, `ADAPTIVE_HISTORY`, `PREDICTIVE_STATE_BASELINE`, `MARKOV_CURRENT_ONLY`, 정규화/드롭아웃 `SMALL_GRU`.
- **엄격한 반증 조건:**
  - `T2`–`T5`에서 `SMALL_GRU` 대비 비열등(`Δ <= +0.002`)을 유지하면서,
  - `T6`류 비식별·허위상관 세계군(`n >= 10`)에서 `SMALL_GRU` 대비 유의미한 개선(Holm `p < 0.05`)과 `ADAPTIVE_HISTORY` 수준 근접을 동시에 달성하지 못하면 **즉시 기각**.

### 후보 축 B: 균일 시퀀스로 도달 불가능한 다단계 상태-잠금(Multi-Step State-Unlocking) 환경에서의 목표 지향 탐구
- **질문:** H015의 `T2`–`T5`에서 `UNIFORM_COVERAGE_SEQ`가 최강이었던 이유는 모든 잠재 상태가 짧은 균일 행동 시퀀스로 쉽게 여기(excite)되었기 때문인가? 만약 특정 잠재 레짐이 **조건부 다단계 행동 조합(예: 4~6스텝 조합 잠금)**을 통해서만 도달 가능하다면, 그때는 경험 기반 능동 시간 탐구(또는 계획 기반 개입)가 `UNIFORM_COVERAGE_SEQ`와 `RANDOM_SEQ`를 공통 `SMALL_GRU` 수신기 기준에서도 능가하는가?
- **핵심 기준선:** `UNIFORM_COVERAGE_SEQ`, `RANDOM_SEQ`, `GENERAL_SEQ_ACTIVE` (`SMALL_GRU` 기반), `UNCERTAINTY_SEQ`, 단순 호기심/상태-방문 카운트 기준선.
- **엄격한 반증 조건:**
  - 동일 에피소드 예산 및 동일 CPU 상한에서, **공통 `SMALL_GRU` 수신기 MSE**와 **잠금 상태 발견률** 양쪽 모두에서 `UNIFORM_COVERAGE_SEQ`와 단순 상태-방문 다양성 기준선을 Holm `p < 0.05`로 이기지 못하면 **즉시 기각**.

---

## 3. 공통 제약 및 사전 조건 (승인 시 적용)

- `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`, `NOT_INDEPENDENTLY_VERIFIED` 유지.
- 공식 E0(`SCIENTIFIC_HOLD`), Continuous CPU(`WAIT_RESOURCE`), H001–H015, Track B, AI-Edison 완전 격리.
- H015에서 확립한 **10종 인과 개입 스위트(직교 불변 음성 대조 + 평균 기준선 차단 + 차단 후 동등 예산 재적응)**, **동일 CPU 상한 매칭**, **공통 수신기 분리 평가**, **파생 시드 포함 전수 시드 감사**를 의무 승계.
- 새로운 격리 패키지(`p18_discovery_core_h016/`)와 신규 미사용 시드 대역(예: `996xxx` 전수 감사 후 확정) 사용.
