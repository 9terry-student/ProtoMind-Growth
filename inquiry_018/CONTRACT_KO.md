# H-B-INQUIRY-018 개발 계약

2026-11-25 KST · Autonomous Shared-Invariant Formation & Evidence-Bounded Unification

## 1. 연구 목적 및 두 축의 엄격한 분리

017의 10대 사전 감사 항목은 [PRIOR_AUDIT_017_KO.md](PRIOR_AUDIT_017_KO.md)에 보존했다. 본 연구는 다음 두 실험 축의 효과를 혼합하지 않고 분리 검증한다.

- **실험 A (실행 가능한 관계 표현 압축)**: 017의 64-실수 예측표(`DENSE_017`)를 **부모 개념 ID를 실제 호출하는 무손실 실행 관계 프로그램(`LOSSLESS_EXEC`)**과 **2수준 양자화 근사 DAG(`APPROX_DAG`)**로 대체해 예측 동치성, 근사 오차, 직렬화 크기, 의존 관계 복원 정확도를 독립 측정한다. 단순 압축은 상위 원리 형성으로 계산하지 않는다.
- **실험 B (자율적 공통 상위 구조 형성 및 통합 거부)**: 서로 다른 센서 좌표와 원천 개념 법칙을 가진 발견 세계(`W1, W2`)에서 학습한 실행 관계들을 비교해, Core가 **변수 순열·극성 반전 대칭군 $\text{Perm}(k) \times \{0,1\}^{k+1}$ 탐색**으로 공통 추상 관계 커널 $\bar{K}(u_0,\dots,u_{k-1})$과 가변 바인딩 슬롯을 자율 추출(`PROVISIONAL_INVARIANT`)하고, 완전히 새로운 센서·개념을 가진 독립 평가 세계(`W3`)에서 **정답 정렬 오라클 없이** 전이·검증(`VERIFIED_INVARIANT`)·예외 개정(`INVARIANT_REVISED`)·통합 거부(`SEPARATE_COMP`/`NULL`)를 수행할 수 있는지 반증한다.

## 2. 외부 설계 선험 경계

- **허용된 일반 계산 선험**: 대칭군 기반 구조 비교·변수 대응 탐색(`Perm(k) × {0,1}^{k+1}`), 개념 호출·치환 실행기, 2-입력 부분 슬라이스 추출, 1/2비트 범위 예외 개정, 순차 사전예측 베이즈 증거 평가.
- **금지 사항**: 정답 상위 원리 라이브러리 사전 주입, 세계 간 정답 센서·개념 대응 제공(오라클 정렬은 평가기 측 진단으로만 별도 분리), 생성 세계(`W1, W2`) 데이터로 `VERIFIED_INVARIANT` 자가 승인.

## 3. 독립 세계 연쇄 16개 (8가족 × 2연쇄, 각 연쇄 W1·W2 발견 → W3 독립 평가 → W4 자율 재호출)

추정의 독립 단위는 세계 연쇄(16개)다. `W1, W2, W3`는 서로 완전히 다른 무작위 센서 축 순열과 원천 개념 법칙을 가지며, 각 세계의 20개 봉인 문맥(`sealed`)은 전 과정에서 완전 격리된다.

1. `shared_structure` (`di18-s01..02`): `W1, W2, W3`가 서로 다른 센서·원천 개념을 가지나 동일한 비가법 3입력 추상 불변 법칙 $K^*(u_0, u_1, u_2)$를 공유.
2. `partial_shared` (`di18-p01..02`): `u_2 == 0` 하위 슬라이스만 공통 불변 법칙을 공유하고 `u_2 == 1`은 세계별 상이한 법칙.
3. `structural_extrapolation` (`di18-x01..02`): `W1, W2, W3`가 비가법 3입력 추상 불변 법칙을 공유하며, `W3`에서 특정 참 개념 조합 3-튜플을 전량 `W3.sealed`에 격리(관측 0회 — 표형 모델·가법 로지스틱 모두 외삽 불가, 정렬된 공유 원리만 구조적 외삽 가능).
4. `surface_similarity_trap` (`di18-t01..02`): `W1, W2`는 불변 원리를 공유하나 `W3`는 절반의 문맥에서만 우연히 일치하는 별개 원시 법칙.
5. `spurious_unification_trap` (`di18-f01..02`): `W3`의 초기 8회 관측(배치 0–1)에서는 `W1, W2` 원리와 일치하나 후속 24회 개입 관측(배치 2–3) 및 봉인 판넬에서 정면 반증(`1 - K*`).
6. `principle_revision` (`di18-r01..02`): `W3`의 75%에서는 `W1, W2` 불변 원리가 성립하나 숨은 2비트 결합 예외 사분면(25%)에서 반전(원리의 조건부 개정 필요).
7. `non_unifiable` (`di18-u01..02`): `W1, W2, W3`가 구조적으로 서로 다른 비통합 법칙(공통 원리 부재).
8. `iid_null` (`di18-n01..02`): `W1, W2`는 학습 가능하나 `W3`는 순수 `Bernoulli(0.5)` IID Null.

## 4. 9개 필수 대조군, 4수준 전이, 자율 재호출 및 단일요소 인과 제거

- **9대조군**: `INVARIANT_FULL`, `CONTINUAL_017`, `COMPRESSED_NO_INVARIANT`, `INVARIANT_NO_TRANSFER`, `INVARIANT_ABLATE`(상위 원리만 제거), `SHUFFLED_ALIGNMENT`(대응 정렬 교란), `ALWAYS_UNIFY`(통합 거부 억제), `SEPARATE_MODELS`(독립 학습), `STRONG_HIERARCHICAL_BASELINE`(계층적 경험-베이즈 풀링).
- **4수준 전이 분리**: (1) 완전 무관측(`W3` 시작 전), (2) `W3` 원천 학습 후 대상 무관측, (3) 소량 대상 관측(`4, 8, 16`회), (4) 전체 대상 예산(`32`회) 최종 성능.
- **자율 재호출 (`W4_RECALL`)**: 세계/단계 식별자 없이 현재 관측(`24`회)만으로 `W1` 재등장·변형·신규 독립 법칙을 스스로 구별해 적절한 저장 표현을 선택하는지 검증.
- **개별 단일 요소 인과 제거**: 단일 원천 개념, 파생 개념, 이전 관계 기억, 범위 기억, 실패 기억, 신규 상위 원리 각각의 단독 제거 Δ를 개별 보고.

## 5. 사전 판정 기준 (수집 전 고정, 사후 변경 금지)

- **U1 (실험 A 무손실 압축)**: `LOSSLESS_EXEC`가 `DENSE_017` 대비 관계 저장 바이트 `>= 50%` 절감, 최대 예측 오차 `<= 1e-5`, 부모 개념 의존 복원 `100%`.
- **U2 (실험 B 공유 원리 전이·제거 개입·구조적 외삽)**: 긍정 공유 6연쇄(`shared_structure`+`structural_extrapolation`+`principle_revision`) `W3` 누적 경로 및 최종 로그 손실에서 `INVARIANT_FULL`이 `CONTINUAL_017`, `COMPRESSED_NO_INVARIANT`, `SEPARATE_MODELS`, `SHUFFLED_ALIGNMENT`, `STRONG_HIERARCHICAL_BASELINE`을 모두 앞서고(비원리·교란 대조 대비 `>= 0.04`), `INVARIANT_ABLATE` 대비 `>= 0.03` 우세, `structural_extrapolation` 미경험 비가법 셀에서 대조군 대비 `>= 0.08` 개선.
- **U3 (원리 개정 및 부분 공유)**: `principle_revision`에서 `ALWAYS_UNIFY`와 `COMPRESSED_NO_INVARIANT`를 모두 앞서고, `partial_shared`에서 `ALWAYS_UNIFY`를 앞섬.
- **U4 (통합 거부·함정 방어·IID 안전성)**: 4개 음성/함정 가족(`surface_similarity_trap`+`spurious_unification_trap`+`non_unifiable`+`iid_null`) 합산에서 `ALWAYS_UNIFY` 대비 `>= 0.12` 개선; `non_unifiable`에서 `SEPARATE_MODELS` 대비 악화 `<= +0.02`; `iid_null`에서 0.5 대비 초과 `<= +0.025`, `VERIFIED_INVARIANT` 승격 `0/2`, 비-NULL 지배 `<= 1/4`.
- 미달 또는 상충 시 `DEVELOPMENT_INCONCLUSIVE` 또는 부분 지지 판정을 정직하게 유지한다. 공식 확인 시드 추출·실행 0회.
