# H-B-INQUIRY-020 인계 및 12절 연구 방향 전환 선언 (→ H-B-INQUIRY-021)

## 1. `020`에서 확립된 영구 자산

1. **`JOINT-MODEL-CELL` 베이지안 셀+모델 내재 불확실성 탐구:** 동일 백본·CRN·미노출 1회 검증 하에서 `RANDOM` (`+0.0940`), `MODEL-BALD` (`+0.0825`), `BALANCED-COVERAGE` (`+0.0473`)을 모두 압도하며 양성 희소 6체인 평균 의미 정확도 `1.000`, 오승인 `0.000`, 부재/귀무 보류 `1.000`을 달성했다.
2. **자율 원천-대상 모달리티 선택:** `ITER-NO-UPPER-GUIDANCE` (`0.5342`)가 고정 일정 `ITER-FIXED-SCHEDULE` (`0.5634`)을 `+0.0292` 앞섰다.
3. **전체 대칭군 주변화 발견 (`ORBIT-MARGINALIZED`):** `iid_null` 3체인 전체에서 다중 세계 오생성 `0/3` 및 `NO-INVARIANT` 대비 무퇴화(`0.7225 == 0.7225`)를 달성했다(단, `SINGLE_SOURCE_PROVISIONAL`은 `S=1`에 `0.5` 사전 질량으로 섞이면 안 되며 별도 저우선 계층으로 격리해야 함이 확인됨).
4. **외삽 및 계층 추론:** `HIERARCHICAL-FULL`이 `STRONG-HIERARCHICAL`과 `pos12` 격차를 `0.0023`까지 좁히고 미경험 외삽에서 `+0.0191` 앞섰다(`NO-INVARIANT` 대비 `+0.2083`).

## 2. 12절 연구 방향 전환 선언

`020`의 두 가지 결정적 반증:
- **탐구 축 종료:** 상위 원리 유도 탐색(`TOPDOWN-JOINT`, `ITER-BIDIRECTIONAL`)은 순수 상향식 `JOINT-MODEL-CELL` 및 `ITER-NO-UPPER-GUIDANCE`보다 실험 B(`-0.0207`)와 실험 C(`-0.0411`) 모두에서 열세였다. 따라서 **BALD 계열 탐색 정책 미세 조정은 주 연구에서 공식 종료**하고 `JOINT-MODEL-CELL`을 표준 하위 탐색 모듈로 고정한다.
- **표현 축 한계 도달:** 원시 카운트 테이블을 대칭군 `Perm(k) × {0,1}^{k+1}`로 나열하는 방식은 `k=4`에서 `207,360` 후보와 `98.4%` 사전 질량 절단을 유발하며, 진정한 신규 연산·개념 합성으로 확장할 수 없다.

## 3. 차기 연구 제안 (`H-B-INQUIRY-021`)

**연구명 제안:** *Autonomous Operator Invention, Compositional Program Synthesis & Theory Genealogy*
- **핵심 가설:** Cold-Start Core가 고정된 `k`-셀 카운트 테이블의 대칭 나열 대신, 원시 경험의 설명 실패와 반복 하위 패턴에서 **새로운 재사용 가능한 연산자(operator/macro)를 스스로 추출·압축·조합**하여 기존에 표현할 수 없었던 고차/다계층 관계 가설을 생성하고, 독립 검증·설명 계보(theory genealogy)·압축력 vs 설명력 비교를 수행할 수 있는가?
- **필수 포함:**
  1. 고정 2-비트/3-비트 테이블을 넘어서는 **경험 기반 신규 연산자 발명 및 다중 합성(깊이 2–3 프로그램 DAG)**
  2. `JOINT-MODEL-CELL` 고정 탐색 모듈 하에서 **표현 발명(연산자 라이브러리 성장) vs 고정 문법 vs 강한 계층 기저선** 비교
  3. 여러 단계에서 개정되는 설명 계보(provenance & revision lineage)와 `SINGLE_SOURCE` 오유입 없는 엄밀한 `IID Null` 안전성

## 4. 보존 및 안전 경계

- 작업트리: `C:\Users\Home1\.codex\.chatgpt-projects\g-p-6ae86a5d2d188191bf4f9a9a72d249e8\inquiry_020_track_b` (`development/track-b-inquiry-020-20261125`)
- 사전 고정 커밋 (`development-04`): `d5d320aecf718414f519b2813523eb4f030d6815`
- CPU 브로커 리스: `3a6d3278b8934d51923d1933c3ea37a5` (`RELEASED`, 활성 리스 `0`)
- `001`–`020` 원시 기록·실패 기록(`development-01..03`)·판정 보존, `world_discovery_b/core.py` 무수정(`203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`), `v0.10.9` 및 `v0.10.10 HOLD` 무수정, 공식 확인 시드 추출·실행 `0`.
