# H-B-INQUIRY-020 사전 감사 및 교차 연구 참고 기록 (`inquiry_021` 기준선)

## 1. 020 기준 보존 상태 (무수정)

- **기준 결과 커밋 (`020`):** `0f722169b4e0311df8686b8a29e87d97531c04d9` (브랜치 `development/track-b-inquiry-020-20261125`)
- **최종 사전 고정 (`development-04`):** `d5d320aecf718414f519b2813523eb4f030d6815`
- **020 원본 판정 유지:** `DEVELOPMENT_INCONCLUSIVE` (실험 A·B·C 모두 사전 기준 미충족).
- **020 원시 아카이브:** `ProtoMind_TrackB_Inquiry_020_20261125.zip` (Drive ID `15naJSoMGzzmfAKDRJ3mDxuDylyzfVhJo`, `275,049 B`, SHA-256 `64da78eed6964f33f9885277cafad063c2ea6dfcc9b6ac80898cb7600011b05a`, MD5 `90d2f8cae73144c636ff0c7b1fdf2c18`).
- **보호 자산 확인:** `001`–`020` 모든 계약·코드·원시자료·실패 기록(`development-01..03`)·판정, `world_discovery_b/core.py` (LF SHA-256 `203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`), `v0.10.9` 공식 확인 자산 및 `v0.10.10 HOLD`, P18 Core, AI-Edison 모두 무수정 보존. 공식 확인 시드 추출·실행 `0`건.

## 2. `020`에 대한 10개 독립 감사 항목

1. **`section12_pivot_to_representation_expansion_triggered` 값 정정:** `020` 평가기에서 `section12_pivot_to_representation_expansion_triggered`는 `false`였다(`TOPDOWN-JOINT` `0.3403`은 `STRONG-GENERAL-ACTIVE` `0.3196`보다 열세였으나 `RANDOM` `0.4136`보다 우세했기 때문).
2. **방향 전환의 성격 명시:** 따라서 `021`로의 방향 전환은 `020` 사전 자동 전환 조건 충족에 의한 자동 발동이 아니라, **상위 원리 유도 탐색의 반복 반증(`Exp B -0.0207`, `Exp C -0.0411`) 및 원시 카운트 표 대칭군 나열의 표현 공간 천장(`207,360` 후보, `98.44%` 절단)에 근거한 연구 가치 재검토 결정**으로 공식 기록한다.
3. **`JOINT-MODEL-CELL` 평균 정확도 vs 검증 복구율 구분:** `JOINT-MODEL-CELL`의 양성 희소 6체인 평균 의미 정확도 `1.000 (100%)`와 독립 검증 게이트를 통과한 검증 의미 복구율 `3/6 (50.0%)`를 명확히 구분한다.
4. **셀 정보이득 수치적분 근사 명시:** `020`의 `cell_epistemic_ig`는 2구간 × 5점 Gauss-Legendre 수치적분 근사이지, 정확한 폐형식(closed-form) 계산이 아니다.
5. **실험 C `ITER-NO-UPPER-GUIDANCE` 해석 제한:** `ITER-NO-UPPER-GUIDANCE`는 모달리티 선택뿐 아니라 내부 탐색 정책(`STRONG-GENERAL-ACTIVE`)과 타깃 추론 백본(`NO-INVARIANT`)도 함께 변경했다. 따라서 `ITER-FIXED-SCHEDULE` 대비 `+0.0292` 개선을 모달리티 선택 단독 효과로 해석하지 않는다.
6. **실험 C 신규 검증 관측 비용 포함:** 실험 C는 원천 라운드마다 `10`회의 신규 검증 관측(`exp_c_fresh_verify_budget`)을 추가로 제공했다. `021`에서는 모든 검증·탐색·학습 관측을 총 실제 관측 비용에 빠짐없이 포함한다.
7. **98.44% 절단 이후 재정규화의 한계:** `207,360`개 후보 중 `1,600`개만 남기고 `98.44%` 사전 질량을 절단한 뒤 재정규화한 주변화는 원래 전체 후보 공간의 정확한 주변화가 아니다.
8. **`SINGLE_SOURCE_PROVISIONAL`의 잡음 오염 보존:** `SINGLE_SOURCE_PROVISIONAL`이 `iid_null`에서 `struct_dom=2`, 초과 손실 `+0.0446`을 일으킨 위험을 보존된 반례로 취급하며, `021`에서는 단일 원천 우연 패턴을 복수 경험 검증 연산자로 승격하지 않는다.
9. **`development-01..03` 실패 보존 및 `development-04` RSS 변경 명시:** `development-01..03` 실패 기록을 보존하며, `development-04`에서 `worker_peak_rss_bytes` 상한이 `192 MiB`에서 `256 MiB`로 변경됐고 과학 판정 기준은 변경되지 않았음을 명시한다.
10. **단위 테스트 범위 한정:** 작은 2-입력 fixture의 `1e-10` 주변화 일치 테스트를 전체 고차원 후보 추론의 정확성이나 모든 최적화 변경의 비트 동치 증거로 과장하지 않는다.

## 3. 공통 연구 관리 지침 및 교차 연구(AI-Edison / P18 Core) 읽기 전용 참고 기록

(주의: 아래 외부 트랙 자료는 **검증 방법론 및 반례 참고용**이며, Track B 모델 통합·상태 병합이나 Track B 실험 증거 합산에 일절 사용하지 않는다.)

- **공인 상태 원장 스냅샷:** `610b0fb2b6f19ab3ae0c37d4e3914837336f7189878d7968b615bb417e2064ac` (`2026-11-22T01:06:04Z`, `PROJECT_STATUS_LATEST.md`, `CROSS_TRACK_RESEARCH_SYNTHESIS.md`)
- **AI-Edison / Codex Continuous CPU (`DEV`, 무결성 `VERIFIED`, 커밋 `75c7df6c745879dcd06389e56a61142c0651a31c`, Rev.165):**
  - 참고 방법론: 경험 기반 설명 구조 조립, 실제 참조 표현에 대한 **사용 차단(block) + 비동치 내용 치환(non-equivalent content substitution) + 원본 복원(restore) + sham 대조**라는 4단계 인과 검증 프로토콜을 `021` 8절의 연산자 인과 검증에 독립 구현하여 채택한다.
  - 한계 인식: `AI_EDISON_MANDATE.md` 명시대로 Continuous CPU 결과(`H-PM-CODEX-C-REFLECTION-REPEAT-OVERLAP-SIGN-42D7` 등)는 실험자 설계 합성 개발 증거이며 Track B Core의 독립 발견 증거가 아니다.
- **P18 Core (`FROZEN_CONFIRMATION`, 무결성 `VERIFIED`, 커밋 `60dac056c1ee5c43681c0433990f4f3f85262969`, Cycle v8):**
  - 참고 반례: (1) P18 `E2` 표현 생성은 `CONTRACT_ONLY` 등급이며, (2) 경계 반례를 단순 무시하는 마진 가드는 개발 비교에서 기각됨(`exp_b1_retention_stabilization.json`), (3) `P18_CORE_MANDATE.md`에 기록된 고정 템플릿(`THRESHOLD_1D`, `PARTITION_2D`, `PRODUCT_2D`), 적대적 선택 편향 Null(`G10`) 실패 및 불완전 기억에 의한 유해 탐구·계산량 비대칭 반례를 `021`의 대조 설계(`FIXED-LARGE`, `STRONG-PROGRAM-SYNTHESIS`, 동일 `max_evals` 예산)에 반영한다.

## 4. 거버넌스 읽기 확인 (`governance_readback`)

- `charter_commit`: `0f722169b4e0311df8686b8a29e87d97531c04d9` (`AGENTS.md`, `docs/RESEARCH_CONSTITUTION.md` P01–P18, `docs/governance/01_MISSION_AND_BOUNDARIES.md`, `03_EVIDENCE_AND_EVALUATION.md`, `tracks/TRACK_B_MANDATE.md`, `AI_EDISON_MANDATE.md`, `P18_CORE_MANDATE.md`)
- `track`: Track B (`DEVELOPMENT_ONLY`, `v0.10.10 HOLD`, 공식 확인 시드 추출·실행 `0`)
- `next_falsifiable_question`: **H-B-INQUIRY-021 — Experience-Driven Operator Invention, Compositional Program Synthesis & Theory Genealogy**
- `core_vs_external_origin`: 최소 원시 문법 `{x_i, not, and, if}` 및 합성 탐색 기구는 `HUMAN_SPECIFIED_PRIOR`, 경험에서 추상화·반례 생성·다계층 합성된 연산자와 프로그램 계보는 `PROTOMIND_CORE_GENERATED`, 환경 법칙 및 의미 평가는 `EVALUATOR_ONLY`.
