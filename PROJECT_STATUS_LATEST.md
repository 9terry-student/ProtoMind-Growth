# ProtoMind-Growth 공식 연구 상태

수집 시각 **2026-11-22T01:49:26.526087+00:00** · 스냅샷 48a06d52c8883afbfc82ad30a9736646a4b53e0f20612d9446a230c5b78d941d

표는 마지막으로 검증된 관측입니다. 현재 상태는 각 스트림의 공식 원천에서 다시 확인합니다.

| 연구 | 상태 | 프로세스 관측 | Revision | 원천 갱신 (UTC) | 신선도 |
|---|---|---|---:|---|---|
| AI-Edison / Codex Continuous CPU | UNKNOWN_OUTCOME | NO_RUNNING_ASSERTION | 165 | 2026-11-22T01:46:00.348333+00:00 | FRESH |
| Antigravity 공식 E0 | SCIENTIFIC_HOLD | UNOBSERVED | 17 | 2026-11-19T08:25:57.346473+00:00 | HISTORICAL_HOLD |
| Antigravity P18 Core | COMPLETED | UNOBSERVED | 8 | 2026-11-22T00:15:31.246771+00:00 | PUBLISHED_CONFIRMED |
| Antigravity Track B v0.10 | COMPLETED_WITH_MIXED_VERDICTS | UNOBSERVED | 6 | 2026-11-21T18:38:35.000000+00:00 | UNVERIFIED_NEWER_CANDIDATE |

- **AI-Edison / Codex Continuous CPU** · Cycle cc-ff7c685ee376 · DEV · 무결성 VERIFIED
  - LOCAL_LEDGER_AND_GIT_ARCHIVE_HASHES · 커밋 67c60d3665133bbda11922b8a2a082ac7cb6311d · 확인 2026-11-22T01:49:26.526087+00:00
  - 실행기가 완료 여부를 검증하지 못함
  - [Git CPU 전체 해시 원장 및 최근 원시 기록](https://github.com/9terry-student/ProtoMind-Growth/blob/67c60d3665133bbda11922b8a2a082ac7cb6311d/continuous-cpu-r000165-67f7ae38ead6cf9a.zip) · [Drive CPU 상태](https://drive.google.com/open?id=1Ipeu_1xCOhb8NbvPM1Rd4DYQbzd-LhVi) · [Drive CPU 메모리](https://drive.google.com/open?id=1xoFn4oUooACko60Jh2NH06RjLieO9zFL)
- **Antigravity 공식 E0** · Cycle ag-1acbffce20092ea8 · HOLD_NO_E0_CONFIRMATION · 무결성 VERIFIED_SNAPSHOT
  - GIT_SNAPSHOT_HASH; LOCAL_MATCHED; DRIVE_MATCHED_HISTORICAL · 커밋 1b92f92ae2d90ab2473ff03f8590bdc587a4cbd2 · 확인 2026-11-22T01:49:26.526087+00:00
  - 공식 E0는 기존 측정 계약이 Core 생성 질문과 독립 검증을 계측하지 못해 보류
  - [공식 E0 상태](https://github.com/9terry-student/ProtoMind-Growth/blob/1b92f92ae2d90ab2473ff03f8590bdc587a4cbd2/research_snapshots/antigravity/state/STATUS.json) · [과거 Drive E0 보류 문서](https://drive.google.com/open?id=1x93Zetk074d6WkqWirdsvik3-nKjB_IQ)
- **Antigravity P18 Core** · Cycle v8 · FROZEN_CONFIRMATION · 무결성 VERIFIED
  - FROZEN_CODE_AND_PUBLISHED_IPC_AUDIT_HASH_CHECK · 커밋 60dac056c1ee5c43681c0433990f4f3f85262969 · 확인 2026-11-22T01:49:26.526087+00:00
  - 프로세스 생존은 원격 게시물로 관측할 수 없음
  - Drive 보고서 비교 MATCHED · 사본 갱신 2026-11-22T00:19:50.647000+00:00
  - [P18 동결 매니페스트](https://github.com/9terry-student/ProtoMind-Growth/blob/60dac056c1ee5c43681c0433990f4f3f85262969/p18_v8/artifacts/CONFIRMATION_FREEZE_V8.json) · [P18 원시 집계](https://github.com/9terry-student/ProtoMind-Growth/blob/60dac056c1ee5c43681c0433990f4f3f85262969/p18_v8/artifacts/CONFIRMATION_RESULT_V8.json) · [P18 독립 IPC 감사](https://github.com/9terry-student/ProtoMind-Growth/blob/60dac056c1ee5c43681c0433990f4f3f85262969/p18_v8/artifacts/SUBPROCESS_IPC_AUDIT_V8.json) · [P18 보고서](https://github.com/9terry-student/ProtoMind-Growth/blob/60dac056c1ee5c43681c0433990f4f3f85262969/docs/P18_V8_SELF_INQUIRY_REPORT_KO.md) · [Drive P18 보고서](https://drive.google.com/open?id=1lsIZJaMzt_1TDCYSLRnkBYkfIXPVsriO) · [P18 E2 표현 생성 계약](https://github.com/9terry-student/ProtoMind-Growth/blob/60dac056c1ee5c43681c0433990f4f3f85262969/docs/P18_E2_REPRESENTATION_CONTRACT_KO.md) · [Drive E2 계약](https://drive.google.com/open?id=1JmaoDW8Efa1y5qpRJOC4rIJBstWkQTgG)
- **Antigravity Track B v0.10** · Cycle v0.10.6 · FROZEN_CONFIRMATION · 무결성 VERIFIED
  - FROZEN_MANIFEST_AND_PUBLISHED_INTEGRITY_RECEIPTS · 커밋 239c1fd2ffca0e44f566f326b0294e0fc4abcdbc · 확인 2026-11-22T01:49:26.526087+00:00
  - 더 높은 버전의 후보가 있으나 동결 증거와 스키마를 검증하지 못함
  - Drive 보고서 비교 MATCHED · 사본 갱신 2026-11-21T18:37:53.729000+00:00
  - [Track B 동결 매니페스트](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/docs/v106_confirmation_freeze.json) · [Track B 실험 원장](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/docs/v106_experiment_ledger.json) · [Track B 최종 보고서](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/docs/TRACK_B_V0_10_6_REPORT_KO.md) · [Drive Track B 보고서](https://drive.google.com/open?id=1j9DXSDnHyi92bAEh0h0xEnLwLvMp6zm-) · [Track B 독립 무결성 영수증](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/results/v106_confirmation_study_a/integrity.json) · [Track B 독립 무결성 영수증](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/results/v106_confirmation_study_b_onpolicy/integrity.json) · [Track B 독립 무결성 영수증](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/results/v106_confirmation_study_d2/integrity.json)

[상태 인덱스](PROJECT_STATUS_INDEX.json) · [교차 분석](CROSS_TRACK_RESEARCH_SYNTHESIS.md) · [조회 규칙](CHATGPT_RESEARCH_STATUS_QUERY_RULES.md)
