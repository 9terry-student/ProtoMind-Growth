# H-B-INQUIRY-021 인계 문서 (→ H-B-INQUIRY-022 제안)

## 1. `021`에서 확립된 확정 돌파 성과

1. **실험 A (`P_A`) 및 안전성 (`P_S`) 최초 완전 통과:** 최소 `{x_i, not, and}` 문법에서 반례 기반 연산자 발명 → `Level 2` 다계층 합성 → 후속 세계 재사용이 `FIXED-BASE` (`+0.2295`), `COMPRESSION-ONLY` (`+0.2295`), `NO-OPERATOR-REUSE` (`+0.2027`), `RANDOM-MACRO` (`+0.2408`), 3배 예산 `FIXED-LARGE` (`+0.2248`), `STRONG-PROGRAM-SYNTHESIS` (`+0.1873`)을 모두 압도했다.
2. **4대 인과 개입 완전 입증 (`10/12` 참조 체인):** `block_use` `+0.1957`, `non_equiv_sub` `+0.5682`, `restore`/`sham`/`inline` 오차 `0.000000`.
3. **압도적 효율 및 완벽한 `IID Null` 안전성:** 전체 24체인 총 워커 CPU `5.92s`, 최대 RSS `22.00 MiB`, `85.25%` 노드 압축(`di21-d01` 6노드 vs 157노드), `iid_null` 검증 연산 `0`건·구조 지배 `0`건·적응형 `NULL` 대비 `-0.0007`.
4. **신규 시간·상태 전이 계열(`stateful_delayed_temporal`) 첫 검증:** 관측 가능 지연 효과 2체인에서 `LIBRARY-GROWTH` `0.4799` LL / `89.1%` 규칙 정확도(`di21-t01` `100%`, `0.2995` vs `FIXED-BASE 0.6104`).

## 2. `021` 반례에서 도출한 차기 연구 제안 (`H-B-INQUIRY-022`)

**연구명 제안:** *Cross-Validated Program Synthesis, Non-Isomorphic Online Revision & Latent-State Memory Operators*

`021`의 4가지 구체적 반례를 직접 해결한다:
1. **과적합 교정 (`di21-h01` 반례 해결):** 합성된 깊은 AST의 예측 확률을 훈련 표본 적합도가 아닌 **교차검증/순차 prequential 증거(CV/prequential MLL)**로 가중·보정하여 과확신 미경험 외삽 붕괴(`1.2229`)를 제거한다.
2. **비동형 온라인 반례 국소 개정 (`di21-p01..03` 반례 해결):** `XOR(P, b3)`와 동형인 1-비트 반전 대신 **비동형 예외(`if (b3 & b4) then const_0 else P` 또는 이질 예외 규칙)**가 순차 배치 도중에 도착하는 환경에서 `local_counterexample_revision`의 실질적 이득·`W1` 스냅샷 보존·`W4` 재사용을 검증한다.
3. **적응형 예산 배분 (`di21-s01..03` `MAJ3` 기회비용 해결):** 라이브러리 호출 후보가 초기 배치에서 유의한 이득을 못 내면 평가 예산의 절반을 원시 `{not, and}` 합성으로 자동 전환하여 이질 세계 기회비용을 제거한다.
4. **잠재 상태 메모리 연산자 발명 (`di21-t02` 부분 관측 반례 해결):** 시간 계열에서 1-스텝 관측 창으로 풀리지 않는 숨은 상태 $z_{t+1} = f(z_t, a_t, s_t)$를 위해, Core가 **1-비트 내부 재귀 상태 레지스터(`state_t = call(OP_trans, state_{t-1}, a_{t-1})`)**를 자율 합성·검증할 수 있는지 시험한다.

## 3. 보존 및 안전 경계

- 작업트리: `C:\Users\Home1\.codex\.chatgpt-projects\g-p-6ae86a5d2d188191bf4f9a9a72d249e8\inquiry_021_track_b` (`development/track-b-inquiry-021-20261125`)
- 사전 고정 커밋: `a691c9557fcec9eadedfdef29542766eff6d2f78`
- CPU 브로커 리스: `6be84fc092804df7bad2415c6ab2f79b` (`RELEASED`, 활성 리스 `0`)
- `001`–`021` 원시 기록·판정 보존, `world_discovery_b/core.py` 무수정(`203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`), `v0.10.9` 및 `v0.10.10 HOLD` 무수정, 공식 확인 시드 추출·실행 `0`.
