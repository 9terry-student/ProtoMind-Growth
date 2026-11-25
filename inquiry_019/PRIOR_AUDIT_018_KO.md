# H-B-INQUIRY-018 인계 감사 및 추가 독립 감사 기록 (`inquiry_019` 사전 기준)

## 1. 018 최종 보존 상태 검증 (재실행 없음)

- **GitHub 원격·로컬 일치:** 브랜치 `development/track-b-inquiry-018-20261125`
  - 부모 커밋 (`017`): `e503724a30fd7cba57a837a46eba23da537724d1`
  - 사전 고정 (`precommit`): `4bcad2700bc97d068408b54be572f7778870a007`
  - 최종 결과 커밋: `b9ad93aa575fb60c64368dfb4406afe627b2e583` (로컬 HEAD = 원격 HEAD, 작업트리 깨끗함)
- **Drive 원시 아카이브:** `ProtoMind_TrackB_Inquiry_018_20261125.zip` (`1VWWX-ZIcTem3Lsz1_IAlvNwxgxyNumyd`, `233,417 B`, SHA-256 `a306a9991c378dff9b69b2abd4e5daa0cc03a2fc026c8f4f0d96a063e10e1fdf`, MD5 `c522dad08672bcf57f59279355489c43`, 51개 항목 / 내부 manifest 50개 파일)
- **CPU 브로커:** `C:\pm-ag-workspace\broker\ledger\leases.sqlite` 전체 `324/324` 리스 `RELEASED` (`018` 리스 `8f08b63b4bfc4a708ea64e2176c9f142`, `actual=10.3125s`, 활성 워커 `0`)
- **보호 자산 무수정:** `world_discovery_b/core.py` LF SHA-256 `203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`, `v0.10.9` 공식 확인 자산 및 `v0.10.10 HOLD` 무수정, 공식 확인 시드 추출·실행 `0`건.
- **018 원본 판정 유지:** `DEVELOPMENT_INCONCLUSIVE` (`U1`·`U3` 통과, `U2`·`U4` 미충족). 018의 코드·원시 기록·평가·보고서·판정은 일절 수정하지 않는다.

## 2. 018 보존 성과

- **실험 A 무손실 실행형 관계 표현:** 학습된 실행 프로그램(`RelationProgram`)이 이를 펼친 64-부동소수점 밀집 표 대비 평균 **`74.55%`** 저장량을 절감하고 예측 오차 **`0.0`**을 달성했으며, 부모 개념 ID를 실제 호출하는 구조를 확보했다.
- **공유 원리 및 회상 부분 성과:** 공유 원리 정책은 일부 환경에서 개별 학습·기존 지속 학습을 앞섰고, 원리 및 수정 전문가 제거 시 `pos6` 평균 로그 손실이 `0.0531` 악화됐다. `W4_RECALL`은 이전 관계 재등장 회상 `6/6`, 전체 16체인 정확도 `11/16`이었다.

## 3. 018 추가 독립 감사 8항목 (019 설계에 직접 반영)

1. **`U2` 평가기 누적 경로 기준 및 보고서 정정:** `inquiry_018/evaluate.py` (L235–240)는 `pos6_final_ll`뿐 아니라 `pos6_cum_traj_ll`에서도 `COMPRESSED_NO_INVARIANT`, `SEPARATE_MODELS`, `SHUFFLED_ALIGNMENT` 대비 `0.04` 이상 개선을 요구한다. 실제 누적 경로 이득은 각각 **`+0.0302`**, **`+0.0302`**, **`+0.0072`**로 모두 `0.04`에 미달했으며, `pos6_final_ll`의 `SHUFFLED_ALIGNMENT` 대비 이득도 `-0.0055`로 미달했다. 따라서 `018` 보고서의 "9개 세부 조건 중 8개 통과" 서술은 실제 평가기 코드와 불일치하므로 본 인계 감사 문서에서 공식 정정한다(018 원본 파일 및 `DEVELOPMENT_INCONCLUSIVE` 판정은 그대로 보존). 또한 `018`의 `pos_6` 정의는 `shared_structure + structural_extrapolation + principle_revision` 6체인이었음을 명시한다.
2. **`SHUFFLED_ALIGNMENT`의 대칭군 동치류 재진입 결함:** 기존 `SHUFFLED_ALIGNMENT`는 8셀 커널을 무작위 셔플한 뒤 전체 대칭군 `Perm(3) × {0,1}^4` (96개 변환)를 다시 탐색하므로, 3-비트 균형 불리언 공간에서 원래 관계의 대칭 동치류에 재진입할 수 있었다(`di18-s02`). `019`에서는 원래 대칭 궤도 밖(`min Hamming >= 2` over full symmetry group)임을 수학적으로 검증한 `SHUFFLED-OUTSIDE-ORBIT` 대조군과 4-입력(`k=4`) 구조를 도입한다.
3. **3-입력 불변량의 경성 2-원천 바인딩 차단:** 기존 3-입력 불변량은 `W3`에서 경성 승인된 원천 개념이 2개 미만이면 바인딩 후보 자체가 0건이었다(`di18-s01`, `di18-x02`, `di18-f02`). `019`는 잠정 하위 개념 바인딩(`SOFT-BIND`)과 상위 원리 기반 능동 하위 탐색(`TOPDOWN`)을 직교 분리하여 시험한다.
4. **원리+수정 동시 제거 vs 단일 원리 제거 구분:** `018`의 `remove_invariant_only`는 기본 불변량과 수정 불변량을 함께 제거하는 효과와 섞여 있었거나 단일 구성요소 실행 의존 경로가 엄밀히 분리되지 않았다. `019`는 `remove_base_invariant_only`, `remove_scoped_revision_only`, `remove_both_invariants`, `remove_recovered_concept_only`를 실제 실행 의존 관계에 따라 분리 계측한다.
5. **018 공유 원리의 의미적 범위 명시:** `018`의 공유 원리는 정렬된 저차원 확률 커널(`k <= 3`)의 평균이며, 새로운 논리 연산의 발명으로 과장 해석하지 않는다.
6. **`VERIFICATION`의 통계적 성격 명시:** `018`의 `VERIFIED_INVARIANT` 승격은 `W3` 순차 증거의 상대 로그이득 비교(`>= 1.5`)이며, 독립 확증 표본에 의한 오류 통제와 엄격히 구분한다.
7. **계층적 대조군 강화:** `018`의 `STRONG_HIERARCHICAL_BASELINE`은 정렬되지 않은 셀 인덱스 풀링에 머물렀다. `019`의 `STRONG-HIERARCHICAL`은 **학습 가능한 대칭 정렬 + 연속 공유/축소 계수(`lambda`)**를 갖춘 진짜 계층적 대조군으로 격상한다.
8. **압축 성과의 범위 한정:** `018`의 `74.55%` 절감은 학습된 실행 관계 프로그램을 펼친 64-부동소수점 밀집 표 대비 결과이며, `017` 전체 `KnowledgeStore`에 대한 압축 성공으로 확대 해석하지 않는다.

## 4. 거버넌스 읽기 확인 (`governance_readback`)

- `charter_commit`: `b9ad93aa575fb60c64368dfb4406afe627b2e583` (`AGENTS.md`, `docs/RESEARCH_CONSTITUTION.md` P01–P18, `docs/governance/tracks/TRACK_B_MANDATE.md`, 공인 상태 원장 `PROJECT_STATUS_INDEX.json`)
- `track`: Track B (`DEVELOPMENT_ONLY`, `v0.10.10 HOLD`, 공식 확증 시드 추출·실행 `0`)
- `next_falsifiable_question`: **H-B-INQUIRY-019 — Bidirectional Concept–Invariant Co-Discovery & Count-Preserving Scoped Unification**
- `core_vs_external_origin`: Core의 개념·불변량·정렬·능동 탐색·범위 수정은 격리된 워커 내부 경험에서만 생성(`PROTOMIND_CORE_GENERATED`)되며, 정답 구조·잠재 축·독립 의미 평가는 외부 평가기(`EVALUATOR_ONLY`)에만 존재한다.
