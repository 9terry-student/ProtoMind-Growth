# H013 운영 및 거버넌스

## governance_readback

- charter_sha_or_commit a7bdb81f1e0545e06e9e5dce5d4c30ec0beb28bd. 거버넌스 트리 b7f4ad5d9062a63ac9529602483dc1b18cb7738e. 운영 판본 WDG-GOV-2026-11-23-v1.
- track P18 Core. branch_head H012 로컬·원격 96f3271848d859f56f9e275442535efdf9effa5c, 데이터 9cfcb480f228b28de4d746c76ef04bde8240e93a. H013 격리 경로 C:/pm-ag-p18-h013, research/ag-p18-h013-sequential-discovery.
- research_state DEVELOPMENT_ONLY / SCIENTIFIC_HOLD. 독립 검증 NOT_INDEPENDENTLY_VERIFIED.
- protected_assets 기존 H001–H012, 공식 E0·Continuous CPU·보호 시드·체크포인트·미확정 원격 작업. AI-Edison·Track B는 별도 러너와 원장을 유지했다.
- next_falsifiable_question 동일 출발·관측 수에서 수집한 증거를 학습기 간 교환할 때, 증거 출처·학습기·상호작용 중 무엇이 미래 예측을 설명하는가?
- core_vs_external_origin 실행 가능한 설명의 유형, 모형, 탐색 절차와 평가기는 연구자가 구현했다. 수치 표현·국소 보정·후보 신뢰 가중치와 질문 ID는 관측에서 Core가 생성해 기록했다.

실제 체크아웃에서 AGENTS.md, 헌장 P01–P18 전문, 장기 마스터플랜, docs/governance 전체와 P18_CORE_MANDATE를 읽었다. H012 개발 보고서, 프로토콜, 후속 초안, H011 추가 감사, core/study/world/evaluator, 두 지표 CSV와 ANALYSIS, 감사 및 공개 영수증을 대조했다. H012 작업트리에는 변경·미푸시가 없었고 Antigravity UI는 있었지만 H012/H013 실행 프로세스는 찾지 못했다.

공식 E0 ag-1acbffce20092ea8은 SCIENTIFIC_HOLD, 메모리 revision 23이었다. Continuous CPU cc-4d8c5e2aeb3f는 WAIT_RESOURCE, revision 194였다. 읽기 전용 SQLite에서 종료 리스 323, 활성 0, 슬롯 RESULT 79·FAILURE 10·INTENT 1, INTENT_REGISTERED 3을 확인했다. 미확정 결과 자체는 NOT_VERIFIED이며 재제출하지 않았다. H012 Drive 재다운로드 보관본의 100,783,852바이트 SHA-256 및 내부 1,136개 문서를 전수 대조했다. 완료 패널을 재실행하지 않았다.

역사 검색은 Git 6,718개, 시드 레지스트리 2개, 보존 ZIP 내부 파일 20,991개, 과거 명시 수치 187개를 포함했다. 초기 후보 989101·989605는 과거 코드·확증 기록에서 발견해 실제 실행 전에 제외했다. 새 56개 뿌리는 중복 0으로 진단 2개·평가 54개로 분리했다. 보조·반복 난수는 같은 세계의 명시적 스트림 키다. 공식 확증 시드를 개봉하지 않았다.

---

## 중단 복구 세션 실시간 거버넌스 및 운영 재감사 (`2026-11-25T02:21:31Z`)

```yaml
governance_readback:
  repo_root: C:/pm-ag-p18-h013
  branch: research/ag-p18-h013-sequential-discovery
  pre_recovery_head: e754d27172e83aba629d1949c61a315342bcf192
  base_h012_head: 96f3271848d859f56f9e275442535efdf9effa5c
  charter: docs/RESEARCH_CONSTITUTION.md @ a7bdb81f1e0545e06e9e5dce5d4c30ec0beb28bd (P01-P18 전문 직접 열람)
  guidance: docs/governance/ @ b7f4ad5d9062a63ac9529602483dc1b18cb7738e (WDG-GOV-2026-11-23-v1 전체 12문서 열람)
  role_file: docs/governance/tracks/P18_CORE_MANDATE.md
  master_plan: docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md
  prior_study_read: p18_adaptive_core_h012/H012_DEV_REPORT_KO.md, p18_adaptive_core_h012/NEXT_PREREG_DRAFT_KO.md
  research_state: DEVELOPMENT_ONLY / SCIENTIFIC_HOLD | NOT_INDEPENDENTLY_VERIFIED
  live_operations_verified_utc: 2026-11-25T02:21:31Z
  live_operations_summary:
    official_e0: SCIENTIFIC_HOLD (ag-1acbffce20092ea8, memory rev 23)
    continuous_cpu: WAIT_RESOURCE (cc-4d8c5e2aeb3f, memory rev 194)
    broker_leases: RELEASED=324 (active=0; 이전 스냅샷 323에서 +1 변화 실시간 확인)
    remote_intents: INTENT_REGISTERED=3 (재제출 금지)
    slots: RESULT=79, FAILURE=10, INTENT=1
    active_python_workers: 0 (AI-Edison / Track B 충돌 없음)
  protected_assets: H001-H012 원본, 공식 E0, Continuous CPU, 동결 확증 시드·체크포인트, 미확정 INTENT, 771105 격리 시드 무변경 보존
  experiment_origin:
    HUMAN_SPECIFIED_PRIOR: 24x16 인코더, 6개 고정 가설 템플릿(HYPOTHESES), Huber-Ridge 갱신 규칙, 질문 점수 함수, 비용·목표 계약
    EXTERNAL_RESEARCH_AGENT: 9종 합성 세계, 4x7 증거 교차 및 순차·기억 절제 실험 설계, Phase 4 관문 계약
    PROTOMIND_CORE_GENERATED: 관측 기반 표현 가중치, 템플릿별 보정 계수, 사후 지지 가중치, 실제 선택된 질문 ID
    EVALUATOR_ONLY: 숨은 회전·부호·메커니즘·잡음 분포·비식별 잠재변수·홀드아웃 참값·오라클(별도 subprocess 격리)
  next_scientific_falsifier: >
    동일 모형 공간(후보 수·특징 공간·파라미터·CPU 상한 일치)에서 핵심 개정기가 일반 다중모형 개정기를 유의하게 앞서는지,
    그리고 기대 정보이득(EVOI) + 자율 중단(abstain) + 범위 인지(scope-aware) 버전 기억을 결합한 탐구 정책이
    일반 능동 학습기보다 공정한 공통 수신기에서도 더 유용한 증거를 획득하는지 검증한다(H014 후보; 미승인·미실행).
```
