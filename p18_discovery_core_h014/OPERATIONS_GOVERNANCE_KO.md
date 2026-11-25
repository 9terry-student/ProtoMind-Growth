# P18 H014 운영 및 거버넌스 감사 (`OPERATIONS_GOVERNANCE_KO`)

```yaml
governance_readback:
  repo_root: C:/pm-ag-p18-h014
  branch: research/ag-p18-h014-hypothesis-formation
  base_h013_head: 2a27039733e415ebbc71de6a956988fc26607595
  base_h013_data_commit: 6333249df351569d20da2d81f3dc9cf983259458
  base_h013_zip_sha256: 7c1313631fb99d8d3ff6bb3b37aaf81efd29d4f91af8daf58ce42407d592e8c9
  charter: docs/RESEARCH_CONSTITUTION.md @ a7bdb81f1e0545e06e9e5dce5d4c30ec0beb28bd (P01-P18 전문 열람)
  guidance: docs/governance/ @ b7f4ad5d9062a63ac9529602483dc1b18cb7738e (WDG-GOV-2026-11-23-v1 전체 12문서 열람)
  role_file: docs/governance/tracks/P18_CORE_MANDATE.md
  master_plan: docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md
  prior_h013_read:
    - p18_discovery_core_h013/H013_DEV_REPORT_KO.md
    - p18_discovery_core_h013/H013_DISCOVERY_ARCHITECTURE_DECISION_KO.md
    - p18_discovery_core_h013/H013_PROTOCOL.json
    - p18_discovery_core_h013/NEXT_PREREG_DRAFT_KO.md
    - p18_discovery_core_h013/evidence/DEEP_SCIENTIFIC_STATS.json
    - p18_discovery_core_h013/evidence/PHASE4_GATE_RECEIPT.json
    - p18_discovery_core_h013/core.py, study.py, evaluator.py
    - p18_discovery_core_h013/EVIDENCE_CROSSOVER_RESULTS.json, FEEDBACK_CAUSAL_ABLATIONS.json
  research_state: DEVELOPMENT_ONLY / SCIENTIFIC_HOLD | NOT_INDEPENDENTLY_VERIFIED
  live_operations_verified_utc: 2026-11-25T02:52:25Z
  live_operations_summary:
    official_e0: SCIENTIFIC_HOLD (ag-1acbffce20092ea8, memory rev 23)
    continuous_cpu: WAIT_RESOURCE (cc-4d8c5e2aeb3f, memory rev 194)
    broker_leases: RELEASED=325 (active=0)
    remote_intents: INTENT_REGISTERED=3 (재제출 금지)
    slots: RESULT=79, FAILURE=10, INTENT=1
    active_python_workers: 0 (AI-Edison / Track B 무충돌)
  protected_assets: >
    H001-H013 원본, 공식 E0, Continuous CPU, 동결 확증 시드·체크포인트,
    미확정 Director INTENT, 771105 격리 시드, AI-Edison/Track B 독립 자원 무변경 보존.
  experiment_origin:
    HUMAN_SPECIFIED_PRIOR: >
      입력/행동 인터페이스, 범용 연산자 집합(단항/이항/국소 게이트), Huber-Ridge 적합기,
      가상 학습 기반 EVOI 수식 및 중단 규칙, 경험적 지지 밀도/범위 추정기, 비용·목표 계약.
    EXTERNAL_RESEARCH_AGENT: >
      8종 합성 개발 세계(W14-A..H), 2x2 요인 및 증거 교차·중단·적용범위 실험 설계,
      동일 용량·동일 후보 수 대조군 및 게이트 기준.
    PROTOMIND_CORE_GENERATED: >
      잔차·반례 경험에서 동적으로 구성한 구체적 계산 가설 표현식(AST)·국소 조건 분기점·
      추정 적용 범위·경험적 지지 가중치·예상 정보가치 기반 실제 선택 질문·자율 중단/보류 결정.
    EVALUATOR_ONLY: >
      숨은 회전·부호·메커니즘·잡음 분포·안정적 비식별 잠재변수·홀드아웃 참값·실현 질문 가치 오라클
      (별도 OS subprocess 격리).
  next_scientific_falsifier: >
    동일 후보 수(K=4)·동일 파라미터/최적화 용량에서 잔차 기반 동적 가설 생성 + EVOI + 자율 중단 +
    학습된 적용 범위가 (1) 고정 템플릿·무작위 구조·일반 특징 탐색·적응 신경망·상징 회귀 대안보다
    미경험 예측에서 실질 이득을 내는지, (2) 획득한 증거가 공정한 일반 수신기에서도 더 유용한지,
    (3) 무변화/비식별 세계에서 유해 탐구를 억제하면서 식별 가능 세계의 학습 이득을 유지하는지 검증한다.
```

## 보호 경계 확인

- `C:\pm-ag-p18-h014`는 H013 원격 검증 HEAD(`2a27039733e415ebbc71de6a956988fc26607595`)에서 분기한 완전 격리 작업 공간이다.
- H014의 모든 변경은 `p18_discovery_core_h014/` 내부로 엄격히 제한하며, `H001~H013`, `docs/`, 공식 E0, Continuous CPU, 동결 확증 시드는 일절 수정하거나 재실행하지 않는다.
- H013 Drive 원시 증거 ZIP(`1SfOg6ivo4aC7meLcwyNKKefPNYzJa5R_`, `69,129,054 bytes`, SHA-256 `7c131363...`, 내부 3,215개 항목)은 로컬 재다운로드본과 함께 시드 중복 감사의 스캔 대상에 포함한다.
