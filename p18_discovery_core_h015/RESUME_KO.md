# ProtoMind-Growth — P18 H015 작업 완료 및 인계 메모 (`RESUME_KO`)

- **연구 ID:** `H-P18-H015-LATENT-STATE-AND-TEMPORAL-DISCOVERY`
- **상태:** `COMPLETED_DEVELOPMENT_STUDY` (`DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`, `NOT_INDEPENDENTLY_VERIFIED`)
- **격리 작업 공간:** `C:\pm-ag-p18-h015`
- **Git 브랜치:** `research/ag-p18-h015-temporal-discovery`
- **기준 H014 HEAD:** `7c0d616cc36bdcbbe6ddbec6d530653aa7a74054`
- **동결 실험 지문:** `df540903de17df15a27b0a914db9c692cb65be737b48265f3d4d1c215606229f` (`H015-DEV-v1`)
- **원시 증거 로컬 경로:** `C:\pm-h015-evidence\dev-v1\` (총 30,667개 `EXCHANGE.jsonl` SHA-256 잠금 검증 완료)

## 완료된 산출물 체크리스트
- [x] Phase 0: 운영 격리 감사, Track B 1차 파일(`scientific_status.json @ 835bdf37`) 직접 확인, 시드 감사 (`evidence/SEED_AUDIT_REJECTED.json` + `evidence/SEED_AUDIT.json`, 54개 신규 루트, 중복 0건)
- [x] 문서: `OPERATIONS_GOVERNANCE_KO.md`, `H014_ADDITIONAL_AUDIT_KO.md`, `WORLD_DIVERSITY_REPORT_KO.md`, `H015_DESIGN_KO.md`, `H015_PROTOCOL.json`
- [x] 구현 & 테스트: `evaluator.py`, `core.py`, `rivals.py`, `study.py`, `audit.py`, `test_h015.py`, `evidence/analyze.py` — `pytest` **8/8 PASSED** (`evidence/TESTS.xml`)
- [x] 실험 완료: `diagnostic`(2), `phase1`(30 + 0.50s CPU cap + 10 causal interventions), `phase2`(30 × 6 real trajectory policies), `phase3`(16 paired `T7` worlds), `aux_scope`(6 worlds × 8 conditions)
- [x] 분석 & 게이트 판정: `LATENT_STATE_CAUSAL_RESULTS.json`, `TEMPORAL_INTERVENTION_RESULTS.json`, `CROSS_WORLD_STATE_REUSE_RESULTS.json`, `AUX_BOUNDARY_SCOPE_RESULTS.json`, `WORLD_METRICS.csv`, `evidence/VALIDATION.json`, `evidence/PHASE4_GATE_RECEIPT.json` (`gate_passed: false` → Phase 4 `NOT_TESTED`)
- [x] 보고서 & 초안: `H015_DEV_REPORT_KO.md`, `NEXT_PREREG_DRAFT_KO.md`
- [x] GitHub 푸시 + Google Drive 단일 아카이브 업로드 + 인증 클라우드 재다운로드 검증 + `evidence/PUBLICATION_RECEIPT.json` 커밋 완료
  - Data Commit HEAD: `1e1a07b3e4e6af52470f1460e8589099e7fe72d1`
  - Drive Folder: `p18_discovery_core_h015_20261125` (`169925rPKL4jRqnwqW-qU136Fz24J9VV4`)
  - Drive Archive ZIP: `ProtoMind_P18_H015_Dev_20261125.zip` (`1dquZlltp_vQ4_kR0RGOe6lzv7pLSWX9F`, `6,502,899` bytes)
  - SHA-256 (로컬 == 클라우드 재다운로드 == G: 마운트): `bfb4fdba38a3bdc606ed25327a41ee51b62a4b671513394d892e5f2ad895bd43` (매니페스트 248/248, GitHub 공통 파일 27/27 일치)

## 가설 최종 판정 요약
- `H15-A`: `SUPPORTED_IN_DEVELOPMENT` (`CORE` `0.0626` vs `MARKOV` `0.2019`, Holm `0.000134`, 10종 인과 개입 입증)
- `H15-B`: `INCONCLUSIVE` (`GENERAL_GRU_TRANSFER`가 4/4 `T7` 하위 조건 모두 우세)
- `H15-C`: `SUPPORTED_IN_DEVELOPMENT` (`SMALL_GRU` `0.0600`이 `DISCOVERY_CORE` `0.0626` 및 `0.50s` CPU cap `0.0676`을 모두 능가)
- `H15-D`: `COUNTEREXAMPLE_OBSERVED` (`UNIFORM_COVERAGE_SEQ` `0.0514`/`0.0505`가 모든 능동 시간 탐구 정책을 능가)
- `H15-E`: `COUNTEREXAMPLE_OBSERVED` (`ACTIVE_BOUNDARY_PROBE_6` `0.3095`가 `UNIFORM_BOUNDARY_EXPLORE_6` `0.2134`에 0/6 패배)
- `H15-F`: `SUPPORTED_IN_DEVELOPMENT` (조건부: `T1` 거짓 메모리 `0/5` 억제 성공, 그러나 `T6` 비식별 세계에서 `3/5` 거짓 메모리 오작동 `0.1971`)
- Phase 4: `NOT_TESTED` (진입 게이트 불충족)

## 절대 준수 사항
- H016 후보 연구(`NEXT_PREREG_DRAFT_KO.md`), 모델 통합, 공식 확인 연구는 별도 승인 전까지 시작하지 않는다.
- H001–H014, `docs/`, 공식 E0, Continuous CPU, Track B, AI-Edison은 무변경 상태를 유지한다.
