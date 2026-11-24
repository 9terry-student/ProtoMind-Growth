# H-B-INQUIRY-009 governance_readback

2026-11-24 KST · Track B · 개발 전용 (`DEVELOPMENT_ONLY`)

- **기준 커밋 및 원시 보존:** 기준 결과 커밋은 `H-B-INQUIRY-008` 최종 커밋 `f7f5ab335aad40586d1393e0db0ca791fe63e205`이다. `001`–`008`의 모든 원시 자료·코드·계약·`DEVELOPMENT_INCONCLUSIVE` 판정은 수정하지 않고 보존한다.
- **`H-B-INQUIRY-008` 추가 사전 감사 인계 기록 (원시 파일 무수정):**
  1. `GROW-A`/`GROW-Q`의 거짓 구조 승인 분류 노드는 각각 `28`개 / `20`개였으며, `GROW-A`는 `iid_null`에서도 `3`개의 거짓 승인이 발생했다.
  2. `008`의 순차 Fisher 검정은 매 사후 관측마다 반복 검토(repeated peeking)를 수행해 다중 시점 보정이 누락됐으며, 깊이-2 쌍 분할에서는 사후 실행 확률로 고/저 분기 그룹을 재정렬하는 데이터 의존적 분기 선택(data-dependent branch grouping) 문제가 존재했다.
  3. `008`의 6대 조건 통과 노드 `78`개 / `81`개는 트리 내부 노드 수(깊이-2 제안 1건이 최대 3개 내부 노드를 생성)이며, **독립 발견 개념 수**가 아니다. `009`에서는 독립 후보 수·독립 승격 제안 수·최종 구조 노드 수·독립 검증 개념 수를 엄격히 분리 집계한다.
  4. 기존 개념 테이블(`verified_concepts`)은 원본 행동의 관계가 `regime_revision`에서 반례 축소(`RETIRED`)돼도 자동으로 폐기·갱신되지 않았다. `009`에서는 제9절 원칙에 따라 개념 등록·재사용 방식 자체는 유지하되, 원본 폐기 후 잔존하는 **오래된 개념(`stale_concepts_after_source_retirement`)**을 명시적으로 감사 기록한다.
  5. `008`의 하드 커밋 지연은 유력한 실패 가설이었으나 아직 독립 절제 실험으로 입증된 인과 원인이 아니므로, `009` 실험 A의 **고정 계보 재생(`HARD-008` vs `SOFT-PRED`, `HARD-GATE` vs `SOFT-PRED-GATE`)**으로 하드 커밋 지연의 순수 인과 효과를 직접 절제한다.
- **분리 원칙 및 근사 명시:** `COMPRESS_WITH_CONCEPT`는 별도 후속 가설로 분리하며 `009`에 혼합하지 않는다. `009`의 성장 트리 모델 평균은 전체 트리 공간의 완전 베이지안 사후분포가 아닌 **사후 순차(prequential) 근사 모델 평균**임을 명시한다.
- **독립 실행 경계 및 보호 자산:** 신규 작업트리 `inquiry_009_track_b`, 브랜치 `development/track-b-inquiry-009-20261124`, 패키지 `inquiry_009/`, Drive 폴더 `track_b_inquiry_009_20261124`. `world_discovery_b/core.py` (LF SHA-256 `203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`), `001`–`008` Drive 아카이브, `v0.10.9` 확인 자산, `v0.10.10` 공식 확인 HOLD, P01–P18, P18 Core, AI-Edison 무변경. 공식 확인 시드 추출·실행 0건.
