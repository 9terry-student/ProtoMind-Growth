# ProtoMind Track A — 실험 증거 원장 (v1.1~v1.6)

- 기록 기준: **2026-11-05 KST**
- 상태: **역사적 증거 요약**. 업데이트 시 이전 실험을 삭제하지 않는다.
- 실험 원본: [Drive 공식 폴더](https://drive.google.com/drive/folders/1_oNITQkQr-flj0yheywvdHAFY6eDdO0R)
- 장기 목표: [마스터플랜](PROTOMIND_LONG_TERM_MASTER_PLAN.md)
- 자율 학습 계획: [Track B Origin](TRACK_B_ORIGIN_RESEARCH_PROGRAM.md)

> **중요**: 아래 수치는 연결된 Drive 보고서·원시 ZIP과 이 대화에서 확인된 기록에서 옮겨온 것이다. 실험 간 과제·데이터·학습 시간·계약 조건이 다르므로 버전 번호순으로 NMSE를 나열해 학습 성능의 지속 향상을 주장하지 않는다. 수치에 대한 최종 재검토는 원시 결과 ZIP, 데이터/코드 해시, 체크포인트 및 실행 환경에서 수행한다.

## 1. 상태 및 증거 등급

- **구현**: 소스에서 기능이 존재함. 동작 증거와 별도.
- **CPU 테스트**: 해당 런타임에서 단위/통합 테스트를 통과함.
- **CPU 실험**: 실제 모델 학습·측정이 완료됨.
- **GPU 실험**: 실제 CUDA 학습/평가 로그 확인; GPU가 설치되었다는 사실만으로 대체 불가.
- **복구 GPU 실험**: 첫 실행 실패를 보존하고, 수정 후 원래 성공 결과+재실행 결과의 합으로 완료.
- **미실행/가설**: 아직 모델/데이터 상의 실험 증거가 없는 계획.

CPU/GPU 간 차이, 첫 실패와 복구 성공, 제한된 seed, 최대 과제 규모, 모델 내부 구조 보존/수정 여부를 반드시 보존한다.

## 2. 원본 아키텍처 및 구현 전제

- ProtoMind의 원본 v2.3 핵심 vendor 모듈 5/5 SHA-256이 보존되었음이 다수 버전에서 보고·검증됨.
- 원본 StudentRouter는 byte query/key 및 learned Attention, 관련 표현/투영을 포함. 원본 v2.3과 새 Track A adapter/학습 로직의 차이는 별도로 추적한다.
- 초기 지식 세포 **0개**를 요구한 후속 연구 조건은 v1.5/v1.6의 실험에서 검사됨.
- Central/Cache/Peripheral/Hold, 기능 세포, 개념 생명주기, DAG/합성, revision/snapshot/live, Shadow Router는 버전을 거치며 단계적으로 추가·검증됨.
- v1.2 Poly-10/SVD는 사람이 준 기저/수치해법. v1.3 이후 신경 함수 learner와 **혼동 금지**.
- Track A는 알려진 소규모 수학적 task 인터페이스/문법 등 사람에 의한 선험 설계가 남아 있음. **이 사실은 Track B 목표와 구분**.

## 3. 버전별 역사

### v1.1 — 초기 기능과 외삽

- 2 Central 세포를 사용하는 초기 제한 기능 경로.
- 초기 seed17/23에서 ID NMSE 대략 0.009~0.012, 양수 외삽 NMSE 대략 0.29~0.35가 관찰됨.
- 이 시기의 성과로 prior-free 자율 개념 생성, 일반적 지속 학습, 장기적 지식보존을 주장하지 않는다.
- [v1.1 Source](https://drive.google.com/file/d/1-uc7Ic8KTcKFTc6OKuDQ4x55JIDRHyuq/view)
- [v1.1 GPU review](https://drive.google.com/file/d/1jPW4hL3K92Aw_Vu1lqJ4pqB-OeGrdcKr/view)

### v1.2 — 정밀한 Poly-10 기반 수치 검증

- 10개 미리 정의된 최대 3차 다항식 기저, CPU float64 SVD를 통한 계수 적합.
- 3.0e-15 수준의 ID NMSE와 1.0e-14 수준 양수 OOD NMSE 등 매우 작은 오차 관찰(일부 시드 평균 ID 약 2.3e-15, OOD+ 약 8.5e-15).
- **상대적으로 낮은 오차는 인간이 고정한 Poly-10 표현과 선형 대수 수치해법의 성과**. 세포가 임의의 함수를 사전지식 없이 발견했다는 증거가 아님.
- 36 신규 pytest + 66 legacy unittest = 102 통과로 보고됨.
- GPU worker가 실험을 실행하지만 수치 SVD는 CPU에서 수행되는 혼합 경로.
- 제한된 반복 합성 workload에서 Cache 속도 향상 관찰; Router no-aux의 차별 이득은 확립되지 않음.
- [Source](https://drive.google.com/file/d/1yZwSdHsH_lzKtib48rGFlcFsZgPybSuO/view)
- [Validation](https://drive.google.com/file/d/1w1LYZIYpCzOzW_WKDj1xLYgbj_4phr-3/view)
- [GPU Results](https://drive.google.com/file/d/19SfqLCwudYgNe3L4Y4_OwY9kCAiv71Jo/view)
- [GPU Analysis](https://drive.google.com/file/d/1bDSksH5QMzhlk344gTL62Apmb_VxGEp0/view)

### v1.3 — 신경 기반 함수 learner·Router/세포 ablation

**구조**
- 각 함수의 실제 MLP 2→32→32→1, SiLU, Adam.
- Neural branch에서 Poly/SVD를 학습 단계에 사용하지 않음.
- 3개 seed 137/149/163 × 11 variants = 33 runs.
- CPU 60 신규 + 66 legacy = 126개 테스트 통과로 보고됨.

**GPU 3 seed 평균 NMSE (3가지 입력 평가)**
| Variant | ID | OOD+ | OOD- |
|---|---:|---:|---:|
| Dynamic neural | 0.000477517 | 0.150079 | 0.313623 |
| Static slots | 0.000492604 | 0.162370 | 0.142985 |
| Noncell neural | 0.000424580 | 0.168607 | 0.232612 |
| Noncell total-matched | **0.000115130** | **0.081110** | **0.093669** |
| Router no-aux | 0.000477517 | 0.150079 | 0.313623 |
| Router frozen | 0.484216 | 1.112784 | 2.034921 |
| Dynamic shared | 0.0198932 | 0.492353 | 0.624079 |

- Dynamic의 예측 NMSE가 총량 비교 noncell보다 더 높고 GPU 학습 시간도 더 컸음.
- 동일 출력에 대한 세포 제거/교환 영향은 인과 기여를 보여주지만, 구조적 우월성까지 증명하지 않음.
- seed163에서 1개 Cache가 반복 추론을 약 2.15배 빠르게 했으나 최대 출력 차이 약 0.10389 발생. 다른 시드는 Cache 0; 정확성/일반적 비용 우위 미확립.
- Shared-feature dynamic에서 한 seed가 크게 실패; 소수 시드와 과제 범위를 확대 해석하지 않음.

**중요한 첫 GPU 실패/복구**
- 최초 33 runs 중 15 성공, 18 실패.
- 오류: CPU RNG state가 CUDA checkpoint 복원 과정에서 GPU 텐서가 되어 set_state에서 ByteTensor 오류 발생.
- 변경: routing_generator.set_state(obj['rng'].cpu()).
- 최종 33/33 성공은 **최초 성공 15 + 재실행 성공 18**의 합. 전체가 첫 시도부터 통과한 것이 아님.
- [Source](https://drive.google.com/file/d/1fAeFfgfH5eiQKkA_ELxUS-fvJw9pzDfF/view)
- [Validation](https://drive.google.com/file/d/1JJL6ianMZsONCikUF6hyxesSnGn9xZTL/view)
- [First failed GPU ZIP](https://drive.google.com/file/d/1kbA0XjQ5hZXRi9TiiDebsGix5fbTWoRf/view)
- [GPU RNGFIX completed ZIP](https://drive.google.com/file/d/1Cxw_lszSqavfDMJQGZ6wv2LphaaGo__g/view)
- [Research Interpretation](https://drive.google.com/file/d/1_JuRoaDGMQZ4VO5G8ftemKNO_Ip6JmAu/view)

### v1.4 — 8단계 순차학습·예산 회계·합성 DAG

- CPU 82 pytest + 66 legacy = 148 테스트 통과.
- 최종 CPU 분석 3 seed × 3 budget × 8 variants = 72 main runs, 33 ablations, 12/24 기능 정상/압력 조건 16 = **121 runs**.
- 추가된 8단계 sequential evaluator, phase×query 매트릭스, 의도적 수정/alias/합성, 가중치 및 저장/연산/시간 예산, Cache 정확도 gate.
- 평균 망각은 최종 phase 8의 수정+과거 snapshot 보존 스트레스가 섞였으므로 단순 catastrophic forgetting만 측정한다고 보지 않음.

**동일 파라미터 상한 예산의 CPU 3 seed 평균**
| Model | Final ID NMSE | Average forgetting | Worst forgetting |
|---|---:|---:|---:|
| Dynamic | 0.208474 | 0.155474 | 0.582049 |
| Static Slots | 0.208474 | 0.155474 | 0.582049 |
| Total-matched Noncell | **0.014388** | 약 0 | 0.000001 |
| Replay | 0.023383 | 0.004283 | 0.051514 |

- Dynamic 전체 wall 약 5.184초 vs total-matched 약 2.750초(파라미터 상한 조건). Dynamic의 적응 사건 시간 약 3.875초.
- Dynamic/Static Slots 예측이 동일한 조건이 있음: 독립적인 아키텍처 우월성 미확립.
- 주 workload Cache 후보 153개 중 **채택 0개**; 별도 통제 반복 workload에서 동작 경로만 검증.
- Scale12/24는 별도 seed251의 탐색 실험이며 다수 시드 일반화 증거로 사용 금지.
- compute는 여러 연산의 **proxy**이며 실제 FLOPs와 다름. Logical bytes 역시 물리 VRAM/RSS 전체와 같지 않음.
- **v1.4 자체 GPU는 실행되지 않음.**
- [Source](https://drive.google.com/file/d/1SuFwM2zsec4S6OCr3jp2pK0eAGPbRCmF/view)
- [Validation](https://drive.google.com/file/d/1fLwC2zrU5hDDKgfyH01I3zv4Bgf2nSE-/view)
- [Continual Learning Analysis](https://drive.google.com/file/d/1uc5lTq13XkArVEit4pe1EIuiB8ddPNr6/view)
- [CPU Results](https://drive.google.com/file/d/1V8vuChf2KP8_q5BscNb6Gyy8RJiDFkqZ/view)

### v1.5 — 버전 기억과 안전한 지식 보존

**구현과 검증**
- Concept ID와 Revision ID, Snapshot vs Live 참조 분리.
- 부모 수정 후 과거 Snapshot 출력 최대 절대 차이 **0**(세 시드, 3 revision 전환).
- 의존성 있는 Live DAG/Cache 즉시 차단 후 독립 데이터로 재검증.
- Hold 후보 격리·원자적 승인/롤백, 거짓 병합 차단, 참조 revision 삭제 방지, 메모리 압력에서 비보호 기능 회수.
- phase5 저장 후 별도 프로세스에서 phase6 재개; checkpoint 및 이전 정상 파일 보존.
- 반복 **동일 입력 배치** Cache: 세 시드 총 **1,536 적중**, MLP 리프 **4,608회 호출 감소**, 해당 배치 절대 오차 0. 일반 workload의 경제성 증명이 아님.
- CPU 93 테스트 통과, 6 CUDA tests는 CPU에서 skip, 66 legacy pass.
- 시드211/223/239: 각 9/15/27개 기능 관찰, 8단계 학습 종료.

**GPU 증거**
- Kaggle T4×2 두 장, device별 테스트 확인, 세 시드 8단계 완료 및 phase5→6 복원.
- 최종 Snapshot DAG NMSE: seed211 7.40e-7, seed223 4.04e-6, seed239 1.58e-6.
- 최종 Live DAG NMSE: seed211 4.37e-7, seed223 2.63e-6, seed239 4.94e-7.
- 일반 Router 경로 seed211 NMSE 약 **0.08797**; snapshot/live 경로와 동일한 안정성을 확보하지 못함.

**남은 간섭**
- 세포 함수 가중치 고정+새 C 추가만: 기존 선택 변화 **0/6**.
- Router만 새 C query로 학습: 기존 선택 변화 **6/6**.
- 제한적 rehearsal: 약 **5/6** 회복, 새 C 습득 약 **1/3**.
- 결론: 기능 기억의 보존과 일반 query의 올바른 세포 선택은 구별해야 함.

자료:
- [Source](https://drive.google.com/file/d/1mjkd6Afpwq_ozEBd4pAj2VH2-1jUFmY5/view)
- [Validation](https://drive.google.com/file/d/1H2QoXyjHAzb_ZuhbgPSb82Ub5G2lNBNr/view)
- [Memory Lifecycle](https://drive.google.com/file/d/1GwJ1JKJb1BzHHVIrIf2EfP-0CR5CFt6p/view)
- [GPU Results](https://drive.google.com/file/d/1bgzAJSQEjwNAZadS2sDl5wrWLvys1qdI/view)

### v1.6 — Shadow Router 안정화 및 확장 실패

**CPU**
- Track A pytest 102 통과, 0 실패, CUDA 전용 9 skip; v2.3 legacy 66 통과.
- v1.5와 동일 데이터/공통 checkpoint의 A/B/C 실험(211/223/239):
  - 직접 Router 갱신: 기존 선택 0/6, 신규 C 3/3, 기존 ID NMSE 0.2127368.
  - 제한적 rehearsal: 기존 5/6, 신규 1/3, 기존 ID NMSE 0.03053725.
  - **Shadow 승인(Replay·Distillation 등): 기존 6/6, 신규 3/3, 기존 ID NMSE 3.731597e-06.**
- Replay 단독/Distillation 단독/Top-1 margin 단독도 해당 작은 실험에서 6/6·3/3 달성, frozen Router는 6/6 보존하지만 C 0/3.
- 28 steps CPU 훈련 중앙값: 직접 약 0.180s, replay 약 0.226s, distill 약 0.275s, replay+distill 약 0.243s.
- Router 93,440 parameters, Shadow Adam tensor copy 약 681,535 bytes. 저장/계산 오버헤드 공개.
- 독립 11단계 순차학습 307/331, 두 시드 각각 **10/12 query 승인**, 최종 top-1 80%, coverage 100%의 강제 실행에는 20% 선택 오류.
- 4/8/16 후보: 승인. **32/64 후보: 신규 query HOLD**, 기존 보호 기능은 유지.
- 관찰상 모호한 query의 명시적 abstention 동작은 기능적으로 가능하지만 강제 실행 평가와 구분해야 함.

**GPU 첫 시도와 복구**
- 최초 GPU 실행의 CUDA 회귀 및 211/223/239 ablation은 성공.
- 307/331 순차학습 **시작 전** device peak-memory 통계 초기화에서 RuntimeError: Invalid device argument.
- 최초 ZIP은 성공한 실험과 실패 로그 모두 보관, Drive 업로드 VERIFIED ≠ 실험 PASS.
- 같은 원래 Kaggle session에서 메모리 계측 초기화 경로를 수정, 307/331만 재실행.
- 복구 ZIP의 결합 결과: 테스트 통과, ablation 3/3 + 11단계 시퀀스 2/2, 필수 GPU jobs **5/5 PASS**, 이전 실패 로그 및 patch 보존.
- GPU 최종 top-1: 두 시드 80%, 신규 습득 10/12, 32/64 HOLD 재현.
- GPU 시드307 final ID NMSE 약 0.08152, 시드331 약 0.07015; CPU 시드307 0.07035, 시드331 0.07015. 단순 완전한 CPU/GPU 수치 동일이라고 주장 금지.
- **MEMFIX를 다음 공식 배포/노트북에 영속 반영할 필요**가 있음.

자료:
- [Source](https://drive.google.com/file/d/1wow3oNW8bQF9_rmiIDqIjyaU5ffvJ49j/view)
- [Validation](https://drive.google.com/file/d/17AqmECtXKWDwSvM72Et1QXo2ip8lht0E/view)
- [Router Stability](https://drive.google.com/file/d/1Q19xLlx82rf66WhCKvAl3bdTF3Mwl0lG/view)
- [CPU Results](https://drive.google.com/file/d/1CpAqopBn2e9-vrbS6Vct-ce6Uh65lXjm/view)
- [First failed GPU ZIP](https://drive.google.com/file/d/1BDgQOh8PE6VeuhSRLGXWM52s2pTWP6O7/view)
- [Final MEMFIX GPU ZIP](https://drive.google.com/file/d/13fXt1Ypi3kb6bna8vQ2K_p8oPhjuBh2V/view)

### v1.7 — CPU 및 Tesla T4×2 실험 완료; 자연 검색 능력 여전히 취약

- **실제 소스/CPU/GPU 검증 완료**. CPU 116 통과·12 CUDA skip, GPU T4×2 각 17 통과; seed937/941 모두 4→256 활성 세포 단계와 fresh/resume 완료. 원본 v2.3 파일 5/5 해시 일치.
- Full·natural embedding top-k·Central 단계 검색, 승인된 계약 확인, `APPROVED/ABSTAIN/UNAVAILABLE` 분리, Hold 재시도, Calibration, 체크포인트·MEMFIX 반영.
- 동일 A/B/C 회귀: 기존 선택 **6/6**, 신규 C **3/3**, 과거 평균 ID NMSE **3.7316e-6**.
- 동일 v1.6 데이터의 신규 32/64 첫 승인 **0/4**. 호출자가 제공한 새 support 128행/독립 gate 64행 이후 32 **2/2**, 64 **1/2** 재승인; 64의 남은 1건 안전 보류. 원인은 학습한 셀 자체의 gate 실패가 아니라 Shadow Router 충돌 및 일부 과거 margin 하락.
- 별도 함수군 CPU 256 활성 셀: 신규 2/2 재승인, 기존 평가 10/10 유지, 전체 query **12/22 정확 실행**, 실행 12건 조건부 오류 0, 미지 0/8 수락.
- GPU 256 활성 셀: seed937 마지막 신규 `HOLD`/공개 후보 128, seed941 `APPROVED`/공개 256. 두 seed 전체 **11/22 정확 실행**, 신규 1/2 승인. 활성 셀 수와 공개 후보·승인 query 수는 같지 않음.
- **자연 검색 Recall@4/8/16/32 = 0/14, 0/14, 1/14, 1/14.** Witness 포함 Recall@8은 **12/14**, 하지만 이미 승인된 계약/데이터를 이용한 것이지 보이지 않은 query에 대한 자연 검색 능력의 증거가 아님.
- Kaggle 노트북의 직접 업로드는 `KAGGLE_SECRET_UNAVAILABLE`로 실패; 실제 GPU 실험은 PASS. GPU ZIP은 인증된 Drive API로 **별도 업로드 및 검증**. 자동 업로드 경로의 현지 Secret 연결 재검증 필요.
- **해석 가능성(P17)**: 세포·Router·후보·승인 trace가 연구자에게 내부를 설명할 수 있는 기반이지만, 인간이 이해 가능한 실제 개념 형성과 인과 충실도는 아직 검증되지 않음.
- [v1.7 실험 상세 기록](TRACK_A_V1_7_VERIFIED_REPORT.md)에서 소스/CPU/검증/확장/GPU 원시 링크와 비용·실패 사항 확인.


## 4. 대조군과 주장 제한

| 주장 | 현재 증거로 가능한지 |
|---|---|
| 함수 입력-출력 적합 신경 세포가 작동 | v1.3 이후 제한된 수학 task에서 가능 |
| 기존 snapshot 계약은 revision 후 보존 가능 | v1.5 CPU/GPU 통제 실험에서 가능 |
| 새 query 학습하면서 기존 선택을 보호 | v1.6의 작은 3시드 A/B/C 조건에서 가능 |
| 더 많은 후보에서도 안정적 새 지식 승인 | v1.7에서 **추가 관찰로 32 후보 2/2, 64 후보 1/2 재승인**, 실패 1건 보류. 자연 검색 여전히 약함 |
| 동적 세포가 동등 예산 비세포 모델보다 일반적으로 우수 | **입증되지 않음**, 초기 버전은 반대 결과 |
| 인간 언어/문법 없이 자체 물리·인과 개념 발견 | **Track B 미구현**, 증거 없음 |
| 언어 없이 학습하면 편향이 완전히 사라짐 | **근거 없음** |
| 일반지능·문명 발전 | **장기 비전**, 입증 안 됨 |

## 5. 다음 업데이트 시 필수 제출 정보

1. 버전/Track/실험 목적 및 사용자 원칙과 연결.
2. 실험 상태: 미실행/테스트 통과/실패/복구/부분 완료.
3. 공식 소스 ZIP/노트북/결과 ZIP/보고서 Drive URL 및 실제 확인 여부.
4. source SHA-256, 관련 원본 vendor SHA-256과 변경 이력.
5. 시드, 데이터·환경 시드, 파라미터 수, 입력/관찰 수, steps, device, checkpoint resume.
6. 주요 지표의 평균·최악·변동성과 실패 조건, 예산 회계 범위.
7. 원래 baseline의 같은 조건 측정, 공정성 제한, 새 실험이 배제하지 못한 대안 설명.
8. 보존해야 할 음성 결과·사용자가 새로 확정한 설계 변경.
9. 후속 연구 질문과 Track A/B의 간섭 또는 지식 주입 위험.

**실험 원장은 지식 축적을 위한 것이며, 좋은 수치로 프로젝트를 홍보하기 위한 문서가 아니다.**
