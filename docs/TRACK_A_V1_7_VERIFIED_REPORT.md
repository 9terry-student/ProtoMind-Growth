# ProtoMind Track A v1.7 — 검증된 실험 결과 및 해석 가능성 관점의 후속 과제

- 기준일: 2026-11-05 KST
- 상태: **CPU 기능 검증 + Kaggle Tesla T4×2 실제 실험 완료**.
- 제공 정보: 연결된 Google Drive 검증/비교/확장 보고서 및 실제 GPU 결과 ZIP을 읽어 확인. 별도의 소스 파일별 코드 감사를 전부 실시한 것은 아니다.
- 상위 원칙: [연구 헌장 P17: 개념 형성·내부 판단 과정 관찰 우선](PROTOMIND_LONG_TERM_MASTER_PLAN.md).
- 원본 보존: 공식 Drive 폴더 `1_oNITQkQr-flj0yheywvdHAFY6eDdO0R`.

## 1. 주요 산출물과 실행 추적

| 종류 | 공식 기록 |
|---|---|
| [v1.7 Source ZIP](https://drive.google.com/file/d/112kbC_2cHiiedcZPhA7am6TKqvc1BCzS/view) | 472,878 bytes / 공식 Drive 폴더 부모 확인 |
| [Kaggle T4×2 Notebook](https://drive.google.com/file/d/1KEG4AkbfyFDc9TFAMI8AyCVMN449k99S/view) | 372,104 bytes / 3 code cells, 0 Markdown, 0 embedded weights (검증서) |
| [CPU Results ZIP](https://drive.google.com/file/d/16HJ_k5CrhIJvtMSM-UVnw3n0leBgUchk/view) | 29,000,936 bytes |
| [Validation.md](https://drive.google.com/file/d/1nOefeE-9CXGYqOwM_vs2fxVcpJgZ-lzt/view) | 테스트·GPU 실행·원본 해시·수정 기록 |
| [Scalable Routing](https://drive.google.com/file/d/1hmafRZv-iQ8a5CS1Fjr5jMZZH0ikz7dy/view) | 검색 Recall, 승인/보류, 예산, calibration, 크기별 원시 요약 |
| [v1.6 vs v1.7](https://drive.google.com/file/d/1G0vsHCa1b3IA0ZA-JU266vo5R6-rIoHH/view) | 동일 조건 CPU 비교, 수정 범위, 한계 |
| [v1.7 GPU Results ZIP](https://drive.google.com/file/d/1gzBmWrtpyXA5GPa63mHt9R8AfScRO8Tx/view) | **5,530,469 bytes**, 35개 ZIP 멤버, CRC 검사 통과. GPU 상태와 seed 요약 직접 확인 |
| [Kaggle version 3](https://www.kaggle.com/code/terryterry9/protomind-track-a-v17-t4x2/versions/3) | 실제 T4×2 실행과 연결된 노트북 링크 |

실제 GPU ZIP 이름: `ProtoMind_TrackA_v1.7_GPU_Results_20261105_202055_474156.zip`. ZIP 내부 `gpu_execution_status.json`은 `experiment: PASS`, `devices: ["Tesla T4","Tesla T4"]`, `torch: 2.11.0+cu130`, `initial_knowledge_cells: 0`을 기록. 원본 v2.3 핵심 5개 모듈의 expected/packaged/recovered SHA-256 일치.

사용자 보고에 따르면 배포 파일 6종은 이름·크기·부모 폴더·MD5 검증까지 완료되었다. 연결된 Drive에서 Source/Notebook/CPU/GPU 메타데이터의 파일명·크기·공식 부모를 직접 확인했으며, 원본 MD5 전체를 개별 재계산한 것은 아니다. GPU ZIP CRC는 직접 검증.

## 2. 실제 검증 상태

- CPU: **116 passed, 12 skipped** (로컬 CPU PyTorch에서 CUDA 방향 미실행). GPU ZIP 내 `cpu_tests.log`에서도 116 passed, 12 skipped 확인.
- GPU 0/1: **17 passed each**; 나머지 테스트는 deselect됨(각 18 deselected), 통과 수와 전체 선택 범위를 혼동하지 않는다.
- 실제 CUDA GPU 2개 worker: seed **937** (cuda:0), **941** (cuda:1) 모두 `PASS`; fresh 프로세스 + resume 프로세스 모두 exit 0.
- 두 seed 모두 4→8→16→32→64→128→256 활성 개념 세포 규모의 단계 종료; 최종 상태 `complete: true, phase: 256`.
- seed937 256 단계의 `new_status: HOLD`, `admitted_candidate_count: 128` (활성 셀 256 ≠ 승인/공개 후보 256).
- seed941 256 단계의 `new_status: APPROVED`, `admitted_candidate_count: 256`.
- GPU allocator peak allocated: seed937 **84,663,808 bytes**, seed941 **84,655,104 bytes** (약 80.7 MiB); process-wide peak GPU RAM이 아닌 PyTorch CUDA allocator 지표.
- GPU seed937/941 총 runtime 각 약 228.82s/224.08s(개별 summary의 집계 범위 기준). GPU/CPU runtime을 단순 공정 비교로 해석하지 않는다.
- GPU 256 단계 보고: 최종 신규 승인 **1/2**, 정확 실행 **11/22** (사용자 검증서·비교 보고서). CPU는 256 단계 **12/22**. CUDA에서 CPU와 완전히 동일한 성능 재현은 아님.
- Kaggle 자동 Drive 업로드: `KAGGLE_SECRET_UNAVAILABLE`로 실패, **학습 실패가 아님**. 인증된 Drive API로 결과를 **별도로 업로드하고 검증**했다고 보고됨. 다음 노트북에서는 Kaggle Secret `RCLONE_CONF_B64`의 사용 가능 여부와 실패 시 비밀 없는 로그/대체 업로드 상태를 별도 확인.

## 3. 구현된 기능적 추가

- `track_a_v17`에서 Full / learned embedding top-k / Central 우선 검색, StudentRouter hard top-1 선택, 선택의 승인 Revision 일치 검사.
- `APPROVED`(검증된 실행), `ABSTAIN`(증거 부족/선택 충돌), `UNAVAILABLE`(명시적 계약의 무효/회수/Cache·DAG 의존성 문제) 분리.
- Hold 상태 보존/추가 관찰 후 재학습·재승인. 실패 원인으로 검색 누락, 승인 충돌, 과거 query margin 회귀 등 분리.
- Calibration용 별도 개발 자료를 사용; softmax gap을 직접 참 확률이라고 가정하지 않음.
- Snapshot/Live/Cache/revision/index 무결성, 별도 프로세스 체크포인트 복원, 기존 Shadow 경로를 회귀로 보존.
- 원본 v2.3 StudentRouter 5개 파일 SHA-256 유지; MEMFIX 및 CPU↔CUDA Hold tensor 장치 변환 반영.

## 4. 동일 조건의 개선과 주의

v1.6 A/B/C checkpoint 회귀:
- 기존 A/B 선택 유지 **6/6**, 신규 C 학습 **3/3**, 기존 query ID NMSE **3.7316e-6** (CPU).
- v1.6에서 32/64 후보 신규 첫 승인 실패가 다시 재현됨. 원인: 독립 gate의 기능 셀 적합이 아닌 **Shadow Router의 최종 다른 세포 선택**, 일부 조건에서 기존 query margin/선택의 회귀.
- 동일 v1.6 데이터의 CPU 추가 관찰 후 32 후보 **2/2**, 64 후보 **1/2** 재승인; 64의 남은 1건은 숫자 출력 대신 `ABSTAIN`.
- 각 retry에 **호출자 제공 support 128행과 별도 gate 64행**이 추가됨.
- 새 관찰·재학습 스텝·shortlist 포함 전략이 함께 변경됐으므로 특정 방법 하나가 개선을 유발했다고 단정할 수 없다.
- CPU 새 함수군 256 활성 셀의 두 seed에서 최종 신규 query **2/2** 승인(각 seed의 해당 단계), 기존 평가 query **10/10** 유지. 이 256 scale의 새로운 query를 몇 번 다뤘는지와 전체 오픈월드 학습을 혼동하지 않는다.
- CPU 256 최종 Coverage/전체 정확 실행률 **12/22=54.5%**, 실제 실행한 12개의 조건부 정확도 **12/12=100%**; 알 수 없는 query 잘못된 수락 **0/8**. 전부 보류하면 조건부 정확도 100%가 되므로 반드시 Coverage와 함께 판단.

## 5. 부정적인 핵심 결과 — 자연 검색의 미해결

256 활성 셀, 고정 평가 query 14건에서 **순수 embedding top-k**가 적절한 활성 셀을 포함하는 비율:

| 지표 | 값 |
|---|---:|
| Natural Recall@4 | **0/14** |
| Natural Recall@8 | **0/14** |
| Natural Recall@16 | **1/14** |
| Natural Recall@32 | **1/14** |
| Witness 포함 Recall@8 | **12/14** |

**중요한 차이**: 마지막 12/14는 이미 승인된 query/계약의 witness를 이용해 후보를 안정 포함한 성과다. 처음 보는 query의 의미를 자연스럽게 인식·검색해 성공했다고 해석하면 안 된다.

일부 GPU workload는 256 활성 셀에도 마지막에 **128/256개만 공개/승인 후보**로 사용했다. 활성 수, 공개 집합, shortlist 크기, 이미 보관한 witness 수를 항상 분리 보고한다.

검색기 추가 학습 파라미터 0개라는 비용 장점은 StudentRouter 인코더를 재사용했다는 뜻이며, index·검증·replay·추가 관찰·shadow·시간 비용이 0이라는 뜻이 아니다.

256 CPU 실측:
- Index 73,998 bytes; 구축 최댓값 seed937 8.572ms, seed941 6.596ms.
- Shortlist Router 실행 약 1.38–1.90ms, Full Router 약 9.63–10.83ms (해당 측정 환경과 query 조건에 한정).
- 256 단계 총 승인 약 10.652s (seed937), 8.167s (seed941).
- 자연 검색이 잘 안 맞는데도 witness 주입으로 좋은 결과가 나오는 것은 **개념을 찾는 능력**의 증거가 아니다.

## 6. 해석 가능성 우선의 후속 연구 과제 (PROPOSAL)

사용자 철학 P17에 따라, 다음 Track A 기여는 경쟁 점수보다 **모델이 어떤 증거로 분류·세포 선택·관계·기억 수정을 수행했는지 보여주는 기계적 기록**과 그 충실도 검증에 둔다.

우선 구현할 계측의 예:
1. **Concept provenance**: 후보 생성·승인·거부·revision·병합·회수 때 사용된 경험과 평가 gate, source/seed hash, 예측 오류, 변경 전후 상태.
2. **Retrieval diagnostic**: 자연 embedding 순위, witness fallback 여부, 후보 선별의 누락 사유, 최종 StudentRouter scores/margin, 계약 선택 vs 실제 실행.
3. **Causal intervention**: 세포 제거/교체/라우터 개입, replay/검증 제거, 개념 관계 차단 및 결과 측정.
4. **Analysis-only adapter**: Core는 비언어적으로 유지하고 사람 연구자를 위한 읽기 전용 그래프/타임라인/사후 언어 설명. 설명 생성과 실제 내부 계산의 인과 관계 검증.
5. **No leakage**: witness 수집과 환경 정답/참조 함수를 모델의 자율 학습 증거로 혼동하지 않음.

다음 단계는 Track A만 무한히 늘리기보다 Track B Origin v0.1 **비시각·비언어적 경험→예측→행동→가설 세포**의 소규모 통제 실험을 병행하는 것이 마스터플랜과 더 직접적으로 연결된다. 다만 이것은 **향후 제안**이며 아직 구현/검증된 Track B 성과가 아니다.

## 7. 재현/검토 지침

- 각 seed/scale JSON, raw query별 trace, Hold 이유, Search recall 분모, checkpoint restore를 우선 검토.
- 경로 오류·게이트 실패·과거 선택 간섭은 기능 MLP 오차와 분리.
- 자연 검색과 witness-assisted 성과를 반드시 다른 열에 배치.
- CPU 12 CUDA skip은 GPU 17/장치 pytest과 함께 적고 전부 CPU에서 통과했다고 적지 않음.
- Kaggle에서 `RCLONE_CONF_B64`가 연결되지 않은 현지 자동 업로드 실패는 학습/실험 성공과 별개.
- 원본 Drive ZIP은 삭제/덮어쓰지 않음. 코드를 읽지 않은 기능에 대해 과장된 종합 감사를 선언하지 않음.
