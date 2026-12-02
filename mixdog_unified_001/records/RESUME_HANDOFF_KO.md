# NOUS-JEPA — MIXDOG UNIFIED 001: 연구 인계 문서 (RESUME HANDOFF)

- **현재 상태**: `G_MIXDOG_01_AUDITED_REJECT_LOCKED_AWAITING_USER_DECISION` (비경사 기준 스냅샷 보존 완료; `G-MIXDOG-01` 실행 완료 후 독립 적대적 신경 감사 **REJECT** 수용·추가 경사 실행 전면 중단·잠금 복구)
- **로컬 독립 작업 공간**: `C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo`
- **Git 브랜치**: `research/nous-jepa-mixdog-unified-001` (기준 `a328e58`, 비경사 스냅샷 `2be813b94a852040c6a647cf82c345359f848477`)
- **Drive 동기화 폴더**: `G:\내 드라이브\Claude outputs\MIXDOG\UNIFIED_FOUNDATIONAL_RESEARCH_001\` (공식 루트 ID `1sw7zjAhl20UvIJ8Bs4uDtTaSG2pQish6`)

## 1. 재개 시 즉시 확인 명령 (0 gradient steps)
```powershell
cd C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo
python -B mixdog_unified_001/experiments/run_p0_boundary_check.py
python -B -m unittest -v mixdog_unified_001/tests/test_core_unit.py
python -B mixdog_unified_001/experiments/run_nongrad_suite.py
```

## 2. 현재 검증된 자산 및 감사 상태
- **비경사 기준 스냅샷 (`2be813b`, Drive `NOUS_OPERA_UFR001_NONGRAD_BASELINE.zip`)**: P0 PASS, 15/15 테스트 OK, 3차 독립 코드 감사 **PASS**, 11/12 가설 `SUPPORTED` + `H-M1-3` `NOT_SUPPORTED` (원본 불변 보존).
- **신경 `G-MIXDOG-01` 실행 및 감사 (`docs/06_NEURAL_G_MIXDOG_01_RESULTS_AND_AUDIT_KO.md`, `records/INDEPENDENT_NEURAL_AUDIT_G_MIXDOG_01.md`)**:
  - 실측 계산량 `0.3124 / 2.5 CPU-h`, 시드 `996001–996012` 전용(보호 시드 0건), `y`-판독기 소유권 `216/216 = 0.0`, `is_gradient_locked() == True`.
  - 독립 리뷰어(`review-neural-g01`) **REJECT** 전면 수용: (P1-1) 누적 스텝 `350,400 / 96,000` 초과, (P1-2) 동일 12시드 사후 4회 수정으로 Run 1만 사전 등록 유효(`G-H1/H2 NOT_SUPPORTED`), (P1-3) `RandomOp` 출력 에너지 5%·혁신 에너지 10배 교란 및 게이트 우회, (P2-6) `MatchedFreshGRU.code_proj` 예측 경로 분리(12/12 주장을 철회), (P2-7) 값 복사 잠금 검사 버그(수정 완료), (P2-8) `context_ids` 경계 불일치.
  - 원시 결과 `G_MIXDOG_01_RUN1..4_RESULTS.json`, 루트 JSON 12개, 모델 체크포인트 12개(`.pt`, Drive 전용) 및 감사 기록 전량 보존.

## 3. 다음 세션 행동 (사용자 결정 필요)
1. **사용자 추인 및 신규 승인 요청**:
   - `G-MIXDOG-01` 누적 `350,400` 탐색 DEV 스텝(`0.3124 CPU-h`)에 대한 사후 추인 여부 확인.
   - 모든 P1/P2 교란을 제거한 사전 동결 **`G-MIXDOG-02`** (신규 DEV 시드 `996013–996036`, 출력·혁신 에너지 정합 및 독립 게이팅된 `RandomOp`, 예측 경로 직결 `MatchedFreshGRU`, `(O_t, A_t)` 대칭 경계, 무라벨 다중 시대 연산자 기반 Slab-Subspace 사전 정밀도, 원천별 `G-H1` 및 실제 드리프트 `G-H5`) 별도 승인 요청.
2. **승인 없이 진행 가능한 비경사 작업**: `G-MIXDOG-02` 코드/단위 테스트 사전 구현 및 독립 리뷰어 사전 감사(0 gradient steps), `H-M1-3` 직교 비전이 꼬리 원인 분석.
3. **금지 사항 유지**: 보호 시드 사용 금지, `main`/선행 브랜치/작업공간 수정 금지, 추가 승인 전 gradient 0 steps 유지.
