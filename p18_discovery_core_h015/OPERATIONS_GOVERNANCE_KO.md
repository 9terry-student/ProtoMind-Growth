# P18 H015 운영, 거버넌스 및 공유 증거 감사 (`OPERATIONS_GOVERNANCE_KO`)

```yaml
governance_readback:
  repo_root: C:/pm-ag-p18-h015
  branch: research/ag-p18-h015-temporal-discovery
  base_h014_head: 7c0d616cc36bdcbbe6ddbec6d530653aa7a74054
  base_h014_data_commit: 68f85ff0266ff2735d7e4c49381389112e9c5e33
  base_h014_zip_sha256: aeefa7432ba69360279bb871948625a94bc7753771f7ca6abf86f35ca3867bf5
  charter: docs/RESEARCH_CONSTITUTION.md @ a7bdb81f1e0545e06e9e5dce5d4c30ec0beb28bd (P01-P18 전문)
  guidance: docs/governance/ @ b7f4ad5d9062a63ac9529602483dc1b18cb7738e (WDG-GOV-2026-11-23-v1 전체 12문서)
  role_file: docs/governance/tracks/P18_CORE_MANDATE.md
  master_plan: docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md
  research_state: DEVELOPMENT_ONLY / SCIENTIFIC_HOLD | NOT_INDEPENDENTLY_VERIFIED
  live_operations_verified_utc: 2026-11-25T03:17:16Z
  live_operations_summary:
    official_e0: SCIENTIFIC_HOLD (ag-1acbffce20092ea8, memory rev 23)
    continuous_cpu: WAIT_RESOURCE (cc-4d8c5e2aeb3f, memory rev 194)
    broker_leases: RELEASED=329 (active=0)
    remote_intents: INTENT_REGISTERED=3 (재제출 금지)
    slots: RESULT=79, FAILURE=10, INTENT=1
    active_python_workers: 0 (AI-Edison / Track B 무충돌)
  protected_assets: >
    H001-H014 원본, 공식 E0, Continuous CPU, 연구 원장, 미확정 Director INTENT,
    동결 확증 시드·체크포인트, 격리 시드 771105, AI-Edison 및 Track B 독립 권한·자원 무침범.
    모델 통합·가중치 병합·공통 Core 구현 금지.
  shared_cross_track_evidence_verified:
    track_b_inquiry_019: "G:/내 드라이브/ProtoMind-Archive/track_b_inquiry_019_20261125 (remote development/track-b-inquiry-019-20261125 @ 835bdf37); 독립 적용 범위 검증 안전성·희소 셀 탐색 기아·상위 원리 유도 탐구 반증 참고(모델·생성식 미채택)"
    ai_edison_wdg01c10: "공통 연구 관리 지침 기록 참조(비동치 내용 치환, sham 대조, 함수 동치 치환 한계 검증 방법 채택; 로컬 원시 폴더 미접근으로 지침 요약 출처로 명시)"
  next_scientific_falsifier: >
    부분 관측·지연·히스테리시스·불연속 진동 전환 시간 세계(T2-T5)와 마르코프 대조(T1)·비식별(T6)·세계 A->B 전이(T7)에서
    경험 기반 최소-기억 잠재 상태 Core(DISCOVERY_CORE)가 (1) 현재 관측 전용(MARKOV)을 실질적으로 능가하면서 T1의 과잉 기억을 억제하는지,
    (2) 강한 일반 순차 학습기(SMALL_GRU, LINEAR_STATE_SPACE, PREDICTIVE_STATE_BASELINE, ADAPTIVE_HISTORY)와 공정 비교에서 어떤 고유 이득 또는 동등성을 보이는지,
    (3) 연속 행동열 탐구와 세계 간 상태 재사용이 기능적 이득을 주는지 검증한다.
```
