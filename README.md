# ProtoMind-Growth

**경험에서 지식을 형성하고, 그 지식으로 다음 지식을 구성하는 연구 (Future Knowledge Construction, FKC)**

*Knowledge is not given. It is discovered.*

ProtoMind-Growth는 정답이나 목표 법칙을 미리 주는 대신, 제한된 기초 연산과 직접 경험에서 내부 지식이 어떻게 생기고 바뀌는지 연구한다. 새로 얻은 지식이 다음 질문, 증명, 실행에 실제로 어떤 역할을 했는지 기록하고 검증한다. 모델은 그 과정을 가능하게 하는 수단이고, 발전의 대상은 지식이다.

> **공개 자료 확인: 2026-12-13 KST.** 공개된 FKC 계보에서 확인한 최신 단계는 [FKC-081](https://github.com/9terry-student/ProtoMind-Growth/blob/696d368c34afa715ab9d35a9074f65e53e7c13a4/fkc081/RESULTS_KO.md)이다. 이 문서는 공개 검증 기록을 정리한다. 진행 중인 다른 실험의 결과나 통합 모델 출시, 범용 자율 지능의 달성을 뜻하지 않는다.

## 1. 연구 목표

- **Cold start:** 정답 관계, 인간의 언어·개념·이론에 의존하지 않고 관측과 행동에서 내부 표현을 구성한다. 외부에서 제공한 연산, 후보 문법, 센서, 목표 및 검증 규칙은 명시한다. 언어의 부재가 편향의 부재를 보장하지 않는다.
- **Autonomous inquiry:** 자체 경험에서 미해결 문제를 만들고, 경쟁 설명을 구성하며, 추가 개입으로 예측을 검증하거나 유보한다.
- **Knowledge formation:** 단순 예측기 적합을 넘어 재사용 가능한 관계, 개념, 실행 가능한 도구, 설명 및 이론을 형성하고 잘못된 지식을 개정한다.
- **Future Knowledge Construction:** 축적한 지식으로 미경험 지식을 더 정확하고 효율적으로 구성할 수 있는지 측정한다. 단순 전이·압축·추론 속도 개선과 학습 능력 자체의 지속적 발전을 구별한다.
- **Mechanistic interpretability:** 내부 표현과 상태를 실제로 차단·교체·복원하여 행동 및 학습에서의 인과적 역할을 검증한다. 구조의 분리나 설명문 자체는 해석 가능성의 증거가 아니다.

안정적인 Core는 보존하고, 그 위에서 지식이 쌓이고 재사용되는 과정을 먼저 관찰한다. Core의 한계가 실험으로 확인될 때만 변경을 별도 연구로 검토한다.

개념적 목표 루프 (통합 구현 완료를 뜻하지 않음):

```text
관측·행동 → 내부 상태·표현 → 질문·가설 → 검증 경험
    ↑                                  ↓
새 지식 구성 ← 재사용·학습 능력 평가 ← 지식 형성·반증·개정
```

## 2. 공개 연구 지도

아래 링크는 변경 가능한 브랜치 이름 대신 확인한 커밋의 증거 파일에 고정했다. 별도의 공식 확인 계약이나 독립 평가가 없는 DEV 결과는 확증으로 승격하지 않는다.

| 연구 계열 / 공개 대표 단계 | 관찰한 것 | 중요한 한계 | 근거 |
|---|---|---|---|
| **FKC-081 — 증명과 실행 규칙** | 기존 방향 규칙으로는 시작할 수 없던 일부 식에 대해 새 규칙이 한 단계 처리를 제공했다. | 두 가설 모두 5개 중 1개 계보만 충족해 사전 기준인 2개에 미달했다. 새 함수의 발견이나 자발적 사용을 보인 것은 아니다. | [결과](https://github.com/9terry-student/ProtoMind-Growth/blob/696d368c34afa715ab9d35a9074f65e53e7c13a4/fkc081/RESULTS_KO.md) |
| **FKC-073 — 지식이 만든 근거와 추상화** | 이미 얻은 정리가 낳은 실제 근거를 써서 6개 계보 중 5개에서 새 추상화 38개가 검증 기준을 넘었다. | 종료까지 활성 상태인 추상화는 1개. 후보의 최초 생성이나 다른 경로의 불가능성과는 구분한다. | [결과](https://github.com/9terry-student/ProtoMind-Growth/blob/48a77d16c498bcfb5f04c18a29c6193a23e9bed2/fkc073/RESULTS_KO.md) |
| **FKC-059 — 수정 범위의 합성** | 각각은 실패한 두 변환을 올바른 순서로 합쳐 6개 계보에서 유효한 식 166건을 확인했다. 139건은 이전 기록에 없었다. | 순서를 뒤집으면 반례가 있다. 별도 구성기의 검증 결과이며 Core가 그 범위를 자동으로 찾아 저장한 것은 아니다. | [결과](https://github.com/9terry-student/ProtoMind-Growth/blob/587e1d654f440b535356e3ec4c8c396bbdddecab/fkc059/RESULTS_KO.md) |
| **FKC-013 — 조건부 지식** (12/05 KST) | 미경험 연산자 전이 기준 3/3 계보 충족; 고정 시험 수 기준 탐색 순서 개선 2/3 | 충분조건은 아님. 전체 탐색의 최종 사실 수 동일, 비용 우위 실패 | [결과](https://github.com/9terry-student/ProtoMind-Growth/blob/57f676a9d5727f05c51ddb89bf5e930c6407cc85/fkc013/RESULTS.md) · [상태](https://github.com/9terry-student/ProtoMind-Growth/blob/57f676a9d5727f05c51ddb89bf5e930c6407cc85/fkc013/EXECUTION_STATE.md) |
| **FKC-002 R1** (12/04) | 이론 압축 20–50배, 정체 진단 및 일부 완비화 인증; R1 탐색 지속으로 표본 결정 능력 개선 5/6 | 재사용에 의한 후속 발견 능력 향상 미지지; R1 탐색적이며 인증 손실 사례 | [종합 판정](https://github.com/9terry-student/ProtoMind-Growth/blob/069cc93fc4d59ed3e2adc645221d0db637022f09/fkc002/docs/06_판정_및_연구질문.md) · [R1 결과](https://github.com/9terry-student/ProtoMind-Growth/blob/069cc93fc4d59ed3e2adc645221d0db637022f09/fkc002/results/followup_r1.md) |
| **NOUS-JEPA P1ST-004** (12/03) | 자기 경험 응답 은행의 새 연산 전이 KILL-REP PASS; 비용 회수 KILL-REC 주 INCONCLUSIVE, 후속 PASS | 저차원·재사용에 유리한 블라인드 세계; 후속 PASS 증거력 낮음. 편입 이득·자율 발견·생애 간 성장 미입증 | [최종 보고](https://github.com/9terry-student/ProtoMind-Growth/blob/52017f61d8f4309499547214c43f194ce8eaa87a/mixdog_phase1_single_tool_004/docs/06_P1ST004_FINAL_REPORT_KO.md) |
| **NOUS-JEPA UFR-003 / MIXDOG** (12/02) | 비경사 RUN-A 6/10, Phase B DEV 3/13 지지; 보존 검증 완료 | 통합 루프의 강한 공동 가설 미충족. G-MIXDOG-04 재설계 필요, 잠금 | [인계·판정](https://github.com/9terry-student/ProtoMind-Growth/blob/81cedf351a9f8c124b47a8908bd19136b6832201/mixdog_unified_003/records/RESUME_HANDOFF.md) |
| **NOUS-JEPA F015-O / LCN-1** (12/01 게시) | 경험에서 형성한 기능 지식이 실제 gradient 표현 학습 및 few-shot 학습에 기여 | 닫힌형 직접 학습 대비 우위 없음; 자유 표현 공존·양방향 순환·반복 구조 성장 미완 | [가설 판정](https://github.com/9terry-student/ProtoMind-Growth/blob/a328e585aab18e0d5a87136f9a441777e2e7e6c4/NOUS_JEPA_F015O_05_VERDICT_AND_NEXT_KO.md) |
| **PM-ASTRA Research 006 Q3** (11/30) | 국소 갱신 DEV 지지; 영향 lane 위험 8/8 개선, 안정 모드 오갱신 2/116 | 원인 귀속 2/8; RESET 대비 전체 위험 우위 4/8. 새 잠재 설명의 형성 미입증 | [Q3 보고](https://github.com/9terry-student/ProtoMind-Growth/blob/44fadf8de5bdd040e8071d23b6902d153c3fa0f8/docs/protomind-next/rev4-unified/selective-reuse/nske/r006-q3/PM_ASTRA_R006_Q3_DEV_REPORT_KO.md) |
| **PM-OMEGA v4.2 RPI** (11/29) | 실제 재귀 상태의 인과 기여·편집·복원, 선택적 상태 출생 및 대응 신호 기반 센서 정렬 DEV 지지 | 강한 전체 이력/직접 학습 대비 공동 우위 실패; 생애 비용 회수 반증 | [RPI 결과](https://github.com/9terry-student/ProtoMind-Growth/blob/44fadf8de5bdd040e8071d23b6902d153c3fa0f8/research/omega_v42_rpi_neon/RESULTS_KO.md) |
| **P18 Core H015** (11/25) | 시간적 잠재 상태의 기능 및 일부 인과 개입 DEV 지지 | GRU 및 균일 탐색 반례; Phase 4 미실행, 독립 확증 없음 | [H015 인계·판정](https://github.com/9terry-student/ProtoMind-Growth/blob/87c832acd2d3445de74b52f7d50d350fdce59bdd/p18_discovery_core_h015/RESUME_KO.md) |
| **Track B Inquiry-025** (11/25) | 12개 독립 세계의 행동 범위 대응 잠재 모델 검증 완료 | DEVELOPMENT_INCONCLUSIVE; 긍정 개선 기준 미충족, 확증 HOLD | [과학 상태](https://github.com/9terry-student/ProtoMind-Growth/blob/aab260ca2cf7511d6da16a329afbf3ca3d3fc836/inquiry_025/scientific_status.json) |
| **AI-Edison / WDG-01c16** | 감각이 다른 세계에서 이전 가중치의 실제 행동 기여 DEV 지지, Primary/Replay 40/40 일치 | 동일 예산 공동 우월성 및 비공통 세계 검증 선택 반증; 공식 WDG-01c 미준비 | [WDG 결과](https://github.com/9terry-student/ProtoMind-Growth/blob/79e43aa4ce486811ac85e1899b2ed99ec01d3491/wdg_c16/REPORT_KO.md) |
| **Track B v0.10.10** (11/23) | 비대각 기본 전이 학습으로 오차·거짓 관계 승인 감소; 실제 거짓 관계 제거로 일부 계획 실패 구제 | 독립 확인 시드 미추출. 계획 일반화·원본 비열등성 미확증 | [v0.10.10 보고](https://github.com/9terry-student/ProtoMind-Growth/blob/e21fa5bb02816df5dd2ea6eb4d9927078783ddac/docs/TRACK_B_V0_10_10_REPORT_KO.md) |

### FKC: 공개 실험을 읽는 법

FKC-001~013의 공개 초기 계보는 유한 대수에서 법칙과 도구를 구성하고, 근거가 부족하면 유보하며, 조건부 지식을 새 입력에 쓰는 문제를 다뤘다. [초기 단계별 기록](https://github.com/9terry-student/ProtoMind-Growth/blob/57f676a9d5727f05c51ddb89bf5e930c6407cc85/README.md#future-knowledge-construction)에는 성공과 실패가 함께 남아 있다.

이후 공개된 순수 S/K 계열은 기존 변환을 합성하는 방법([FKC-059](https://github.com/9terry-student/ProtoMind-Growth/blob/587e1d654f440b535356e3ec4c8c396bbdddecab/fkc059/RESULTS_KO.md)), 이전 정리가 낳은 경험을 새 추상화의 근거로 쓰는 과정([FKC-073](https://github.com/9terry-student/ProtoMind-Growth/blob/48a77d16c498bcfb5f04c18a29c6193a23e9bed2/fkc073/RESULTS_KO.md)), 이미 증명 가능한 식을 바로 실행할 수 있는 규칙으로 만드는 과정([FKC-081](https://github.com/9terry-student/ProtoMind-Growth/blob/696d368c34afa715ab9d35a9074f65e53e7c13a4/fkc081/RESULTS_KO.md))을 구분해 검증했다. 같은 함수를 다른 형태로 처리한 사례는 새 함수 발견으로 세지 않으며, 후보를 만들었다는 사실과 실제 전개·행동에서 재사용했다는 기록도 따로 판단한다.

공개 자료는 실험별 조건과 한계를 함께 읽어야 한다. 순수 S/K 기반이라고 해서 후보 생성·개정 절차나 검증 조건까지 외부 설계 없이 정해졌다는 뜻은 아니다. 범용 지능이나 지속적 지식 성장의 입증, 새 안정 Core의 출시를 주장하지 않는다.

### 통합 방향: OMEGA / ASTRA / NOUS

OMEGA의 지속 상태·기능적 개입, ASTRA의 부모 지식 재사용·국소 개정, NOUS-JEPA의 경험 기반 표현 및 학습기 형성은 서로 연결 가능한 연구 후보이다. 통합 시 운영 상태의 계보·복원, 원인 식별과 예측 위험의 분리, 유료 관측 비용, 새 표현의 생성 및 강한 동일 경험 대조를 공통 계약으로 다뤄야 한다. [OMEGA–ASTRA 통합 요구사항](https://github.com/9terry-student/ProtoMind-Growth/blob/44fadf8de5bdd040e8071d23b6902d153c3fa0f8/docs/protomind-next/rev4-unified/selective-reuse/nske/r006-q3/OMEGA_ASTRA_INTEGRATION_REQUIREMENTS_KO.md).

ASTRA의 기존 A3 과학 실패, Stage 0b HOLD, R4-1 공동 실패 및 R4-2 HOLD는 선택적 재사용 DEV 성과로 변경하지 않는다. [Research 006 상태 원장](https://github.com/9terry-student/ProtoMind-Growth/blob/fc6526cb39323b744a30ac6ad8b1b60c9bd6a6dc/docs/protomind-next/rev4-unified/selective-reuse/STATUS_LEDGER_KO.md). 통합 모델 자체의 성능은 미검증이다.

## 3. 공식 운영 상태와 과학 판정

[공개 통합 상태 스냅샷](https://github.com/9terry-student/ProtoMind-Growth/blob/e5395438fa2d16a392ae69846eb45529c098937d/PROJECT_STATUS_LATEST.md) · [공개 상태 자료와 조회 규칙](https://github.com/9terry-student/ProtoMind-Growth/tree/e5395438fa2d16a392ae69846eb45529c098937d)

위 상태 스냅샷의 수집 시각은 2026-12-12 12:39 KST이다. 초기 네 연구 스트림의 기록이므로 FKC 계보의 최신 결과를 대신하지 않는다.

| 공식 스트림 | 마지막 확인된 상태 |
|---|---|
| AI-Edison Continuous CPU | revision 194, WAIT_RESOURCE, STALE; 실행 중이라고 주장할 수 없음 |
| Antigravity E0 | SCIENTIFIC_HOLD; 기존 측정 계약에서 자체 질문과 독립 검증을 계측하지 못함 |
| P18 Core | v8 동결 확인 자료 검증; 이후 H015 개발 증거는 별도 |
| Track B v0.10 | v0.10.6 동결 확인 자료 검증; 이후 버전은 수집기에서 미검증 후보, 개별 개발 원장 참조 |

상태 문서의 오래된 시각, 브랜치 게시일, 프로세스 생존 여부는 서로 다른 정보이다. 원격 파일만으로 로컬 연구 프로세스의 현재 실행을 단정하지 않는다.

## 4. 연구의 출발점과 역사

| 초기 계열 | 보존된 결과와 반례 |
|---|---|
| Track A v1.7 | CPU 및 Tesla T4×2. 자연 검색 Recall@8 0/14, witness 보강 12/14, GPU 256 후보 정확 실행 11/22. [보고](docs/TRACK_A_V1_7_VERIFIED_REPORT.md) |
| Origin v0.1–v0.3 | v0.3 확인 12/12; Split 3/11 독립 감사 실패, E3 직접 전이 악화, CPU/GPU 구조 유형 일치 5/12. [원장](docs/TRACK_B_EVIDENCE_LEDGER.md) |
| Origin v0.4 | CPU/GPU 각 12/12. E4 MSE 0.119991→0.006328, Negative 오인 승인 2/10; 승인·계보 일치 3/12. [보고](docs/TRACK_B_V0_4_VERIFIED_REPORT.md) |
| Origin v0.5 | CPU/GPU 각 9/9. Node-only 계획 46/90→Graph 50/90, 고정 전문가도 50/90; E5-Null 양쪽 27개 승인. [보고](docs/TRACK_B_V0_5_VERIFIED_REPORT.md) |

### 초기 연구 문서

- [장기 마스터플랜](docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md) · [연구 결정과 열린 질문](docs/RESEARCH_DECISIONS_AND_OPEN_QUESTIONS.md)
- [Track A 증거 원장](docs/TRACK_A_EVIDENCE_LEDGER.md) · [Track B Origin 프로그램](docs/TRACK_B_ORIGIN_RESEARCH_PROGRAM.md)
- [Origin v0.1 독립 검토](docs/TRACK_B_V0_1_INDEPENDENT_REVIEW.md) · [v0.2 독립 검토](docs/TRACK_B_V0_2_INDEPENDENT_REVIEW.md)
- [GraphRAG 비교와 연구 방향](docs/GRAPH_RAG_COMPARISON_AND_RESEARCH_DIRECTION.md) · [v0.4 구현](track_b_v04/README.md) · [v0.5 구현](track_b_v05/README.md)

## 5. 남은 핵심 연구 문제

1. **표현과 가설의 생성:** 고정된 후보 선택 및 매개변수 학습을 넘어 경험이 요구하는 새로운 표현·설명 형식을 스스로 형성하는가?
2. **반증과 개정:** 오류를 감지하는 것과 정확한 원인을 식별하는 것을 구분하고, 관측으로 식별할 수 없는 설명에 대해서는 유보할 수 있는가?
3. **지식의 기능과 성장:** 새 지식의 사용이 실제 행동과 새로운 학습을 바꾸는지, 누적 비용을 포함해 처음부터 학습하는 강한 대조보다 유리한지 입증할 수 있는가?
4. **전이와 부정적 전이:** 서로 다른 센서·물리·도구 사이에서 공유 구조를 찾고, 관계없는 지식의 통합을 거부할 수 있는가?
5. **독립 검증:** 블라인드 세계의 구조적 다양성과 판정의 반증 도달 가능성을 사전 확인하고, 여러 독립 세계에서 재현할 수 있는가?

이는 공개된 증거로부터 정리한 공통 미해결 문제이며 새 실험 승인이나 기존 연구 판정 변경이 아니다.

## 6. 저장소 이용과 증거 규율

- `main`: 장기 연구 안내 및 초기 문서. 각 최신 연구는 독립 브랜치의 동결 커밋과 증거 원장을 참조한다. 이 README 갱신은 연구 코드의 병합이나 재실행을 수반하지 않는다.
- [전체 브랜치](https://github.com/9terry-student/ProtoMind-Growth/branches): 공개 연구별 구현과 실험 기록. [공개 FKC-081 실험 기록](https://github.com/9terry-student/ProtoMind-Growth/tree/696d368c34afa715ab9d35a9074f65e53e7c13a4/fkc081)과 [통합 기반 지능의 공개 기록](https://github.com/9terry-student/ProtoMind-Growth/tree/44fadf8de5bdd040e8071d23b6902d153c3fa0f8)에서 해당 버전의 코드와 문서를 확인할 수 있다. 개별 결과를 인용할 때는 브랜치 이름 대신 고정된 커밋 링크를 사용한다.
- 대용량 산출물과 원본 체크포인트의 범위는 각 공개 결과 보고서와 보존 안내를 따른다. 공개 저장소에 없는 자료를 근거로 삼아 새 결론을 발표하지 않는다.

연구 결과는 원래 등록 계약, 개발/확증 경계, 독립 단위, 시드, 비교군 정보·자원 예산, 원시 자료 및 해시를 함께 보존한다. 실패, 유보, 미실행 및 미식별 판정을 삭제하지 않는다. 인간이 지정한 선험 구조, 외부 연구 에이전트가 제안한 구조, Core가 실제 경험에서 생성한 내용을 구별한다. 기능적 기여와 강한 대조에 대한 우월성, 재현성, 발견 능력 향상은 각각 검증한다.

> **현재 결론:** 제한된 도메인에서 내부 지식의 형성·압축·조건부 재사용·인과적 기능을 지지하는 증거가 축적됐다. 그러나 열린 세계에서 새로운 개념과 이론을 스스로 창조하고, 축적 지식으로 학습 능력을 지속적으로 성장시키는 범용 Core는 아직 입증되지 않았다.

**갱신 범위:** 2026-12-13 KST 기준 `main` 연구 안내와 공개 FKC-059·073·081 보고서 및 공개 통합 상태 스냅샷. 코드, 실험 판정, 아카이브 접근 권한과 연구 브랜치는 변경하지 않았다.
