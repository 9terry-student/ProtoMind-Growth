# ProtoMind Track B Origin v0.5 검증

2026-11-06 KST · 고정 확인 시드 3개 × E2/E5/E5-Null · Source SHA-256 `5a64cd4da904e556ca551603249397bd45531e3d6c1ecc98bf22c602849b0829`

[Source ZIP](https://drive.google.com/file/d/1aupn0Q-1Hn-61vsbPb5Xynbbf0W7yH83/view?usp=drivesdk) · [CPU 원시 ZIP](https://drive.google.com/file/d/1qh_DsT_OKZ2sGFLGSo7BtjEVTp3OTjLb/view?usp=drivesdk) · [GPU 원시 ZIP](https://drive.google.com/file/d/12svl7HcGwdDsX5EghDOsnRzfjNxTo6Mu/view?usp=drivesdk) · [코드 전용 노트북](https://drive.google.com/file/d/1ntuh5LScy4VRKDX9qAOP0GuIp2UM8otF/view?usp=drivesdk) · [Kaggle v3](https://www.kaggle.com/code/terryterry9/protomind-track-b-origin-v05-t4x2/versions/3)

- **IMPLEMENTED / TESTED** · 관계 후보 탐색, 독립 Hold, 수치 간선, Snapshot/Live, 재적합, 읽기 전용 추적, 2–4스텝 실제 계획과 단일 간선 개입. CPU 9/9 및 회귀 34 passed·CUDA 7 skipped.
- **EXPERIMENTALLY SUPPORTED** · 해당 설계의 간선이 독립 관찰의 예측을 개선하고 동일 세계 모델·세포에서 선택 행동을 바꿀 수 있다.
- **PARTIALLY SUPPORTED** · E5에서 설계된 행동 쌍 3/3 승인. E5-Null 승인 27건과 E5의 다른 쌍 26건 때문에 관계 특이성은 낮다.
- **REFUTED** · E5-Null에서 Hold 승인 0건이라는 가설. Hold 이득으로 세계의 인과 구조를 식별하는 기준은 이 환경에서 충분하지 않았다.
- **UNVERIFIED** · 더 넓은 환경에서의 인과 구조 식별, 세 세포 이상의 합성, 관계 계층의 이득, v0.5 중 온라인 노드 Split/Merge와 연동된 장기 관계 변경.
- **FAILED** · 첫 평가기의 실제 계획 초기 상태 불일치. 복제와 oracle 도달성 일치 검사로 수정했다. GPU 확인은 v3를 기준으로 한다. v1 CPU 및 CPU shadow의 계획 지표는 초기 상태 공유 버그로 폐기했다. Kaggle v1과 v2의 CUDA 본실험은 CUDA 초기화 전 메모리 통계 리셋에서 실패했다. 이전 원시 결과는 별도로 보존했다.

PASS. Tesla T4 두 장, CUDA 확인 9/9. 회귀 gpu_0 41/41, gpu_1 41/41. Notebook Drive 자동 업로드 FAILED `KAGGLE_SECRET_UNAVAILABLE`. GPU ZIP SHA-256 `47f1e2f89db9242e6ce399b9cf9c6d8893dc3035933ce439c89f2bf91af913c8`. GPU 승인/거절/보류 82/14/0. 공통 경험 해시 9/9. 기능 대응 후 후보 96/96, 공통 후보 판정 96/96, 승인 간선 82/82. 동결 장치 교체 최대 절대 예측차 7.15e-07. CUDA 동일 장치 반복의 동일 본체 해시 2/2. 독립 CPU↔CUDA 본체 해시 일치 0/9. 이식 후 Adam 1·2차 모멘트 최대차 0.

## 22개 연구 질문

| # | 확인 결과 | 원시 근거 |
|---|---|---|
| 1 | 수치 관찰과 실행 행동에서 연속으로 라우팅된 세포 Revision 쌍의 잔차에서 생성했다. | `functional_graph.json`, `experience.jsonl.gz` |
| 2 | 한 스텝 시간 창, Ridge 형식, 19개 기저, 지원 범위 방식, 최대 후보 12개와 Hold 기준을 설계했다. 실제 후보·지원·계수·판정은 경험에서 얻었다. | `protocol.json`, `functional_graph.json` |
| 3 | 독립 Hold에서 빈도 상수와 동일 크기 도착 셀 보정을 초과하는 이득을 요구했다. E5-Null 결과는 그 기준의 한계를 보여준다. | `functional_graph.json`, `edge_audit.json` |
| 4 | CPU 승인 82개. E2 26, E5 29, E5-Null 27. | `result.json` |
| 5 | CPU 거절 14개, A2 보류 0개. 빈도 대조군은 별도 HOLD로 기록한다. | `functional_graph.json` |
| 6 | E5 승인 29개 중 설계된 쌍 외 26개. E5-Null 승인 27개에는 지정 상호작용이 없다. 두 수치는 설계된 항을 식별하는 기준이다. | `node_lineage.json`, `functional_graph.json` |
| 7 | 모델이 환경에서 행동해 관찰을 만들었다. 본체 및 Hold는 사전 시드 탐색, edge fit은 진전 정책, A3는 불일치 기반 별도 행동이다. | `experience_index.json`, `active_relation_testing.json` |
| 8 | E5 단일 간선 제거 870회 중 고정 행동열 예측 67회 변화. | `planning.json` |
| 9 | E5 첫 행동 64회, 전체 행동열 81회 변화. | `planning.json` |
| 10 | E5 실제 성공의 원본−제거 차이 합 +2. 같은 환경 상태에서 양쪽 계획을 실행했다. | `planning.json` |
| 11 | E5 Graph 50/90, Node-only 46/90. 다단계가 필요한 8건에서는 각각 8·5건 성공. E2는 Graph 83/90, Node-only 83/90. | `planning.json` |
| 12 | E5 최종 1-step MSE Graph 0.009280, 무작위 0.011456, 동시 활성 0.011626. 계획 성공은 각각 50·48·49/90. | `edge_audit.json`, `planning.json` |
| 13 | E5-Null A2 후보 33개 중 27개 승인. | `functional_graph.json` |
| 14 | E4에서 노드 정렬을 통과한 원본 간선 26개 중 원본 모듈 재검증 2개. | `transfer.json` |
| 15 | v0.4 E4-Negative 2/10 원형 오인 재현, 최종 1개. v0.5에서는 E4-Negative 노드 Hold 13/15 통과, 기존 간선 독립 재검증 0개. 간선이 전체 성공 차이를 늘린 증거는 없다. | `baseline/*/alignment.json`, `transfer.json` |
| 16 | 노드 Revision 변경 시 일치하지 않는 Live 간선을 보류하고 과거 Snapshot을 유지했다. 독립 근거로 재승인할 수 있다. | `graph_checkpoint.pt`, 테스트 로그 |
| 17 | E5 사전 계산과 실행 870/870 일치. 환경 순서 예측 오차는 Node→Graph 0.016304 → 0.017126. | `preregistered_interventions.json`, `counterfactual.json` |
| 18 | CPU 반복 해시 일치 True. 공통 경험 해시 9/9. 기능 대응 후 후보 96/96, 공통 후보 판정 96/96, 승인 간선 82/82. 동결 장치 교체 최대 절대 예측차 7.15e-07. CUDA 동일 장치 반복의 동일 본체 해시 2/2. 독립 CPU↔CUDA 본체 해시 일치 0/9. 이식 후 Adam 1·2차 모멘트 최대차 0. | `cpu_release_repeat.json`, `cross_device.json` |
| 19 | 간선 학습 계수 912–1140개, 압축 경험 360,788–383,762 bytes/실행. | `result.json` |
| 20 | E5 동등 개수 비그래프 보정 49/90, Graph 50/90. 사전 설계 전문가 50/90. | `planning.json`, `result.json` |
| 21 | 예측용 관계와 일부 행동 개입 효과는 지지. 구조 식별과 일관된 계획 우위는 확보되지 않았다. | `edge_audit.json`, `planning.json`, `transfer.json` |
| 22 | 관계 계층화의 효과는 UNVERIFIED. 우선 분리해야 할 관찰은 셀 오차 보정과 독립 행동 조건의 상호작용이다. | `counterfactual.json`, `analysis_factorial_cpu.json` |

경로는 ZIP 내부 상대 경로다. CPU 확인은 `cpu_release/<환경>-m<모델시드>-e<환경시드>/`, GPU는 `gpu_<i>/cuda/<실행>/`에 있다.
