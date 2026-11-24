# H-B-INQUIRY-017 사전 감사 및 015·016 인계 기록

2026-11-25 KST · 기준 결과 커밋: 015 `f9b9b044d41d19eae7588c4458e5b9a0f93482d9`, 016 `7e6fc9e162596514264fec6c26f76ea8f60f6943`

## 1. 기준 판정 및 보호 자산 보존

- 015의 `DEVELOPMENT_PARTIAL_SUPPORT` 판정과 016의 `DEVELOPMENT_INCONCLUSIVE` 판정, 001–016의 모든 원시 기록·코드·평가 결과는 변경하지 않는다.
- `world_discovery_b/core.py` LF SHA-256 `203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`, P01–P18 헌장, `AGENTS.md`, `TRACK_B_MANDATE.md`, `v0.10.9` 공식 확인 자산, `v0.10.10 HOLD`, P18 Core 및 AI-Edison 독립 경계를 유지한다. 공식 확인 시드 추출·실행 0건.

## 2. 015·016에 대한 7대 독립 감사 명시 항목

1. **배치 사전예측 곱과 결합 주변 우도의 구분**: 015의 가족 내 후보 주변화는 유용한 순차 예측 절차이나, 배치 시작 시점에 고정된 개별 예측 확률의 곱을 공유 모수까지 적분한 엄밀한 결합 주변 우도(exact joint marginal likelihood over shared parameters across within-batch observations)로 해석할 수 없다. 본 연구에서도 순차 배치 근사 우도로 정확히 구분 기술한다.
2. **근사적 예측 메커니즘 명시**: 015의 `Laplace-probit` 예측과 016의 탐욕 범위 선택(`fit_residual_scope`)은 정확한 완전 베이즈 적분이 아닌 **근사적 예측·선택 메커니즘**이다.
3. **015 `failure_records`의 감사 기록 한계**: 015의 `failure_records`는 최종 readout 단계에서 구성된 사후 감사 기록이며, 해당 기록을 후속 단계 학습·후보 생성에서 Core가 실제로 읽고 활용하는 기능은 입증되지 않았다. 017에서는 Core가 런타임에 직접 읽고 쓰는 `KnowledgeStore.failures`를 구현하고 `NO_FAILURE_MEMORY` 절제로 인과 기여를 검증한다.
4. **016 `DISCARD_FAILED`의 정확한 의미**: 016의 `DISCARD_FAILED`는 현재 관측에 따라 범위 수정 후보 집합을 제한하는 대조였으며, 실패한 관계의 영구적인 기억 삭제 대조가 아니다.
5. **016 `NEW_COMP_BASE`의 범위**: 016의 `NEW_COMP_BASE`는 국소 개념표(table) 기반 적합이며, 기존 `COMP_FACTOR`를 그대로 보존하는 범위 수정까지 검증된 것은 아니다.
6. **016 `new_concept_exception`의 기능적 중복 가능성**: 016의 `new_concept_exception`에서 추가 이득(`-0.0012`)이 작았던 것은 015의 3입력 `COMP_TABLE`과 1비트 신규 개념 예외 간에 기능적 중복이 존재했기 때문일 가능성이 크다.
7. **015 능동 탐구 반증 계승**: 015에서 능동 JSD 탐구는 강한 일반 능동 탐색(`ONLINE_GENERAL_ACTIVE`)보다 열세였고, 모든 능동 탐구 정책이 미경험 조합 외삽을 무작위 대조보다 악화시켰다. 017 실험 B에서는 무작위 대조와 일반 능동 탐색을 기준으로 유지하며 JSD의 우위를 연구 성공의 전제로 삼지 않는다.
