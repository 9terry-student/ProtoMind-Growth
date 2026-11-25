# H-B-INQUIRY-019 인계 문서 (→ H-B-INQUIRY-020 제안)

## 1. `019`에서 확립·보존할 성과

1. **카운트 보존 충분통계량 단독 이득 확인:** `BASE-018` → `COUNT-ONLY`만으로 `pos6` `+0.0783`, `scarce_pos6` `+0.0783` 개선.
2. **유효 영역 독립 증거 게이트(`SCOPE-GATED`)로 `018` 함정 결함 완전 해소:** `surface_similarity_independent` 퇴화 `+0.0003` (`018` `+0.1496` 대비 완전 제거), `wrong_invariant_trap` 거짓 승격 `0`건·승인 개념 정확도 `1.000`·`COUNT-ONLY` 대비 손실 `-0.1834` 절감(`M3`·`M4` 통과).
3. **순수 `IID Null` 5대 지표 전원 통과 (`M5`):** 적응형 `NULL` 대비 추가 손실 `+0.0010`, 고정 `0.5` 대비 절대 초과 `+0.0223`, 구조 지배 `0`, 거짓 개념 승인 `0`, 거짓 원리 승격 `0`.
4. **대칭 궤도 밖 교란(`SHUFFLED-OUTSIDE-ORBIT`) 정립:** 전 체인 `min_orbit_hamming = 2` 수학적 검증 완료(`018`의 대칭 재진입 결함 제거).
5. **학습 정렬+연속 축소 계층 기저선(`STRONG-HIERARCHICAL`) 확보:** `pos6 = 0.4471`, 미경험 외삽 `0.7774`라는 진짜 강한 경쟁 기저선 수립.

## 2. `019`가 분리한 3가지 실제 병목 → 차기 `H-B-INQUIRY-020` 직접 표적

`019`는 임계값 조정이 아니라 **메커니즘 수준의 3가지 독립 병목**을 정확히 분리했다:

1. **탐구 정책 병목 (모델-인덱스 BALD의 셀 내부 탐색 기아):**
   - `TOPDOWN`과 `GENERAL-ACTIVE` 모두 마스크 간 불일치(`I(y; m | x)`)만 최대화하여, MAP 마스크 내부의 희소 셀(`di19-s02` `acc=0.750`)과 초기 잡음으로 가려진 축(`di19-w01` `acc=0.500`)을 탐색하지 못해 `RANDOM-EXTRA`(`acc=0.917, LL=0.4684`)에 패배했다.
   - **`020` 해결 설계:** **셀-수준 사후 분산(Beta-Binomial 내재 불확실성) + 모델-인덱스 불일치 + 최소 커버리지 혼합 탐구(Hybrid Cell-Epistemic + Top-Down Disagreement Exploration)**로 탐구 목적함수를 재설계하고, 동일 예산에서 `RANDOM-EXTRA` 및 `CELL-BALD`와 직접 비교한다.
2. **바인딩 다중도 과잉 페널티 및 계층 축소 부재 (`verified_inv = 0/16`):**
   - `SHARED_INVARIANT`가 `all_bds` 전체 수(`-log 1200 ≈ -7.1 nats`)를 일괄 차감하고 고정 `eta=0.5`만 써서 `STRONG-HIERARCHICAL`(`0.4471`, 외삽 `0.7774`)에 완패했다.
   - **`020` 해결 설계:** (a) 대칭군 동치류(orbit) 단위로 2-단계 계층 선험(`log(n_input_combos) + log(n_unique_orbits)` 대신 **유효 자유도/계층 축소 `lambda` 주변화**), (b) 발견 단계에서 `W1`/`W2`의 차수가 다를 때도 **부분 사영/단일 강신뢰 원천 관계의 계층 전이** 허용, (c) 발견 단계에 대칭군 다중도 보정(`log(|unique_alignments|)`)을 추가해 `di19-n01`의 우연 잠정 불변량(`bf=3.40 < log 96`)까지 사전 차단한다.
3. **양방향 루프의 진정한 결합 (`020` 핵심 질문):**
   - **가설 제안 (`H-B-INQUIRY-020`):** *Cell-Epistemic Bidirectional Exploration & Hierarchical Orbit-Marginalized Unification* — 셀 내부 불확실성까지 포착하는 양방향 탐구와 계층 축소형 불변량 추론을 결합하면, `RANDOM-EXTRA`, `CELL-BALD`, `SHUFFLED-OUTSIDE-ORBIT`, `STRONG-HIERARCHICAL`을 모두 넘어서면서 `M3`·`M4`·`M5` 안전성을 유지할 수 있는가?

## 3. 실행 상태 및 안전 인계 메타데이터

- **작업트리:** `C:\Users\Home1\.codex\.chatgpt-projects\g-p-6ae86a5d2d188191bf4f9a9a72d249e8\inquiry_019_track_b`
- **브랜치:** `development/track-b-inquiry-019-20261125`
- **사전 고정 커밋:** `66e92acf281a8a27d6ff4a8bf0766e36c38920de`
- **CPU 브로커 리스:** `e4c096a5d0364e1e8cc1f2dd2fdfdbe1` (`RELEASED`, 활성 리스 `0`)
- **보호 자산:** `001`–`019` 원시 기록·평가·판정 보존, `world_discovery_b/core.py` LF SHA-256 `203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`, `v0.10.9` 확증 자산 및 `v0.10.10 HOLD` 무수정, 공식 확인 시드 추출·실행 `0`.
