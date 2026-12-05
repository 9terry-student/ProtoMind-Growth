# ProtoMind-Growth — 장기 연구 기록

ProtoMind의 연구 철학, **Track A(개념 세포·기억·라우팅의 검증)**와 **Track B(비언어적 자율 경험·개념 형성)**, 실험 증거, 장기 로드맵, 변경 의사결정을 Git 이력으로 보존하는 비공개 연구 저장소.

> 기록 기준일: 2026-11-06 (KST). **이 저장소의 문서는 계획과 기록이며, 제안된 기능을 구현 완료로 간주하지 않는다.**

**최상위 설계 철학:** ProtoMind는 모델이 세상을 어떻게 파악·분류·분석하여 내부 개념을 형성하는지 **관찰하고 검증할 수 있는 연구 플랫폼**을 목표로 한다. 단순 최고 성능보다 내부 메커니즘의 추적 가능성과 인과적 해석을 중요시한다. 구조가 나뉘어 있다는 사실만으로 해석 가능성이 자동 보장되지는 않으므로 별도로 검증한다.

## 읽는 순서

1. [장기 연구 마스터플랜](docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md) — 최상위 목표·철학·설계 헌장·Track A/B 관계·단계별 목표·평가·운영 규범
2. [Track B Origin 연구 프로그램](docs/TRACK_B_ORIGIN_RESEARCH_PROGRAM.md) — 언어와 시각 없이 경험으로 개념을 형성하는 학습 루프·실험·검증
3. [Track A 실험 증거 기록](docs/TRACK_A_EVIDENCE_LEDGER.md) — v1.1~v1.7, 실패 및 GPU 복구, 자연 검색 한계, 원시 산출물 링크
4. [v1.7 검증 상세](docs/TRACK_A_V1_7_VERIFIED_REPORT.md) — CPU/GPU 완료, 256 후보, 자연 검색 실패와 witness 보강의 차이
5. [연구 결정 및 미해결 질문](docs/RESEARCH_DECISIONS_AND_OPEN_QUESTIONS.md) — 설계 선택의 이유, 대안, 후속 검증 질문
6. [Track B 실험 증거 원장](docs/TRACK_B_EVIDENCE_LEDGER.md) — Origin v0.1 구현, CPU·GPU 실행, 개념 형성과 개입 증거
7. [Track B v0.1 독립 검토](docs/TRACK_B_V0_1_INDEPENDENT_REVIEW.md) — 직접 경험과 외부 Hold 검증의 구분, 탐색 신호의 분포 이동, 해석 충실도, 다음 가설
8. [Track B v0.2 독립 검토](docs/TRACK_B_V0_2_INDEPENDENT_REVIEW.md) — 자기 승인, 세포 기여와 후속 연구 가설
9. [Track B v0.3 실험 원장](docs/TRACK_B_EVIDENCE_LEDGER.md) — E0~E3, Refit·Split·Merge·Retire, 환경 간 전이, CPU/GPU 결정 불일치
10. [Track B v0.4 검증 기록](docs/TRACK_B_V0_4_VERIFIED_REPORT.md) — 구조 재현성, Anchored/Action-Effect, E4 정렬과 Negative 반례
11. [GraphRAG와 ProtoMind 구조 비교](docs/GRAPH_RAG_COMPARISON_AND_RESEARCH_DIRECTION.md) — 사용자의 유사성 관찰, 차이, 경험 기반 개념 관계 그래프의 검증 가설

## 기본 위치

- 공식 실험 산출물: [Google Drive / ContraMamba-Archive / ProtoMind-TrackA](https://drive.google.com/drive/folders/1_oNITQkQr-flj0yheywvdHAFY6eDdO0R)
- GitHub: 이 저장소는 연구 계획과 증거의 **텍스트 기록 원본**이며 대형 모델 체크포인트와 ZIP은 기존 Drive에 유지
- 2026-11-05 Track A **v1.7 CPU 및 Tesla T4×2 실험 완료**. 자연 검색 Recall@8 0/14, witness 보강 Recall@8 12/14 및 GPU 256 후보 정확 실행 11/22.
- 2026-11-06 Track B **Origin v0.1~v0.3** CPU·Tesla T4×2 검증 결과 보존. v0.3 E0~E3 12/12 확인 실험, 구조 변경·복원 검증 완료. 단, Split 11건 중 3건 독립 감사 실패, E3 기존 세포 직접 전이 악화, CPU/GPU Full 구조 변경 유형 집계 일치 5/12. [Track B 실험 원장](docs/TRACK_B_EVIDENCE_LEDGER.md) 및 [원시 Drive](https://drive.google.com/drive/folders/1h26OEu_xXRcRhk0FsQLwY2xrhwGu8PQ6)를 최종 근거로 사용.
- 2026-11-06 **Origin v0.4 CPU 및 Tesla T4×2 각 12/12 확인 완료**. 유형별 구조 변경 건수 일치 9/12, 같은 Kaggle 환경의 승인 사건·계보 일치 3/12. E4의 정렬 개선과 E4-Negative의 잘못된 원형 재승인을 모두 보존했다. [검증 보고서](docs/TRACK_B_V0_4_VERIFIED_REPORT.md) · [독립 구현](track_b_v04/README.md)
- 사용자 확정 방향: 후속 연구는 Git 장기계획과 **내부 세계 이해·분류·분석 과정을 관찰하는 목적**을 기준으로 진행. Track A의 설명·검증 가능성 및 Track B의 자율 경험 학습을 함께 고려.

- 2026-11-06 Track B **Origin v0.4 CPU·Tesla T4×2 검증 완료**. E4 자율 정렬에서 예측 MSE 0.119991→0.006328, E4-Negative 2/10 오인 승인. CPU/GPU 변경 유형 집계 9/12이나 전체 승인·ID 독립 계보는 Kaggle CPU shadow↔GPU 3/12 일치. [검증 보고](docs/TRACK_B_V0_4_VERIFIED_REPORT.md).
- **비교 연구(제안, 미구현):** GraphRAG와 비슷한 그래프형 지식 검색을 참고하되 비언어적 Core의 직접 경험·행동 효과·검증된 인과 관계를 중심으로 별도 기능 그래프가 실제 계획에 기여하는지 시험.

- 2026-11-06 **Origin v0.5 CPU·Tesla T4×2 각 9/9 완료**. E5 CPU 계획 Node-only 46/90 → Graph 50/90, 고정 전문가 50/90. E5-Null CPU 27개·GPU 27개 승인으로 환경 관계 식별의 한계를 보존했다. [검증 보고](docs/TRACK_B_V0_5_VERIFIED_REPORT.md) · [구현](track_b_v05/README.md).

## 업데이트 규칙

새 실험마다 성공·실패·부분 완료를 구별하고, 데이터/모델 시드·환경·원시 결과·코드 해시·비교 공정성을 기록한다. 반증된 가설은 삭제하거나 성공으로 고치지 않고, 변경 이유와 과거 상태를 Git 역사에 남긴다. 연구 방향을 정하는 사용자의 명시적 철학과 모델이 제안한 가설을 구분한다.

**언어 없는 내부 지능을 목표로 하되, 언어 부재가 곧 편향 부재임을 뜻하지 않는다.**

## Future Knowledge Construction

[FKC-001 실행 기록](fkc001/EXECUTION_STATE.md)과 [FKC-002 및 R1 실행 기록](fkc002/EXECUTION_STATE.md)은 각 단계의 원래 등록과 판정을 보존한다. [FKC-003](fkc003/RESUME_HANDOFF.md)은 동일한 유한 대수 도메인에서 결정 기억의 재사용 비용, 기존 능력 보존, 새 법칙의 독립 검증을 조사한다. [인수 감사](fkc003/TAKEOVER_AUDIT.md) · [보존 검증](fkc003/ARCHIVE_VERIFICATION.md) · [후속 결과](fkc003/RESULTS.md)

[FKC-004](fkc004/RESUME_HANDOFF.md)는 후속 탐색의 지식 상속 효과와 압축 이론에서의 능력 복원을 시험한다. [결과](fkc004/RESULTS.md)

[FKC-005](fkc005/RESUME_HANDOFF.md)는 에이전트가 직접 생성한 경험으로 실행 가능한 도구를 구성하고, 다음 탐색에서 그 도구를 재사용하는지 시험한다. [결과](fkc005/RESULTS.md)

[FKC-006](fkc006/RESUME_HANDOFF.md)는 에이전트가 만든 도구 사이의 관계를 발견하고, 검증한 관계를 다음 탐색에 활용하는지 시험한다. [결과](fkc006/RESULTS.md)

## FKC-007 연구 기록

[실행 상태](fkc007/EXECUTION_STATE.md) · [연구 결과](fkc007/RESULTS.md) · [재현 및 인수인계](fkc007/RESUME_HANDOFF.md)

## FKC-008 연구 기록

[실행 상태](fkc008/EXECUTION_STATE.md) · [연구 결과](fkc008/RESULTS.md) · [재현 및 인수인계](fkc008/RESUME_HANDOFF.md)

## FKC-009 연구 기록

[실행 상태](fkc009/EXECUTION_STATE.md) · [연구 결과](fkc009/RESULTS.md) · [재현 및 인수인계](fkc009/RESUME_HANDOFF.md)

## FKC-010 연구 기록

[실행 상태](fkc010/EXECUTION_STATE.md) · [연구 결과](fkc010/RESULTS.md) · [재현 및 인수인계](fkc010/RESUME_HANDOFF.md)

## FKC-011 연구 기록

[실행 상태](fkc011/EXECUTION_STATE.md) · [연구 결과](fkc011/RESULTS.md) · [재현 및 인수인계](fkc011/RESUME_HANDOFF.md)

## FKC-012 연구 기록

[실행 상태](fkc012/EXECUTION_STATE.md) · [연구 결과](fkc012/RESULTS.md) · [재현 및 인수인계](fkc012/RESUME_HANDOFF.md)

## FKC-013 연구 기록

[실행 상태](fkc013/EXECUTION_STATE.md) · [연구 결과](fkc013/RESULTS.md) · [재현 및 인수인계](fkc013/RESUME_HANDOFF.md)

## FKC-014 연구 기록

[실행 상태](fkc014/EXECUTION_STATE.md) · [연구 결과](fkc014/RESULTS.md) · [재현 및 인수인계](fkc014/RESUME_HANDOFF.md)

## FKC-015 연구 기록

[실행 상태](fkc015/EXECUTION_STATE.md) · [연구 결과](fkc015/RESULTS.md) · [재현 및 인수인계](fkc015/RESUME_HANDOFF.md)

## FKC-016 연구 기록

[실행 상태](fkc016/EXECUTION_STATE.md) · [연구 결과](fkc016/RESULTS.md) · [재현 및 인수인계](fkc016/RESUME_HANDOFF.md)

## FKC-017 연구 기록

[실행 상태](fkc017/EXECUTION_STATE.md) · [연구 결과](fkc017/RESULTS.md) · [재현 및 인수인계](fkc017/RESUME_HANDOFF.md)

## FKC-018 연구 기록

[실행 상태](fkc018/EXECUTION_STATE.md) · [연구 결과](fkc018/RESULTS.md) · [재현 및 인수인계](fkc018/RESUME_HANDOFF.md)

## FKC-019 연구 기록

[실행 상태](fkc019/EXECUTION_STATE.md) · [연구 결과](fkc019/RESULTS.md) · [재현 및 인수인계](fkc019/RESUME_HANDOFF.md)

## FKC-020 연구 기록

[실행 상태](fkc020/EXECUTION_STATE.md) · [연구 결과](fkc020/RESULTS.md) · [재현 및 인수인계](fkc020/RESUME_HANDOFF.md)

## FKC-021 연구 기록

[실행 상태](fkc021/EXECUTION_STATE.md) · [연구 결과](fkc021/RESULTS.md) · [재현 및 인수인계](fkc021/RESUME_HANDOFF.md)

## FKC-022 연구 기록

[실행 상태](fkc022/EXECUTION_STATE.md) · [연구 결과](fkc022/RESULTS.md) · [재현 및 인수인계](fkc022/RESUME_HANDOFF.md)

## FKC-023 연구 기록

[실행 상태](fkc023/EXECUTION_STATE.md) · [연구 결과](fkc023/RESULTS.md) · [재현 및 인수인계](fkc023/RESUME_HANDOFF.md)

## FKC-024 연구 기록

[실행 상태](fkc024/EXECUTION_STATE.md) · [연구 결과](fkc024/RESULTS.md) · [재현 및 인수인계](fkc024/RESUME_HANDOFF.md)

## FKC-025 연구 기록

[실행 상태](fkc025/EXECUTION_STATE.md) · [연구 결과](fkc025/RESULTS.md) · [재현 및 인수인계](fkc025/RESUME_HANDOFF.md)

## FKC-026 연구 기록

[실행 상태](fkc026/EXECUTION_STATE.md) · [연구 결과](fkc026/RESULTS.md) · [재현 및 인수인계](fkc026/RESUME_HANDOFF.md)

## FKC-027 연구 기록

[실행 상태](fkc027/EXECUTION_STATE.md) · [연구 결과](fkc027/RESULTS.md) · [재현 및 인수인계](fkc027/RESUME_HANDOFF.md)

## FKC-028 연구 기록

[실행 상태](fkc028/EXECUTION_STATE.md) · [연구 결과](fkc028/RESULTS.md) · [재현 및 인수인계](fkc028/RESUME_HANDOFF.md)
