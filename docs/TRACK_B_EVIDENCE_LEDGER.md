# ProtoMind Track B 실험 증거 원장

## Origin v0.1 · 2026-11-06 KST

**EVIDENCE** · 독립 Track B 패키지는 E0 결정론 및 E1 비선형·부분 관측 환경에서 수치 관찰과 정수 행동으로 온라인 경험을 수집했다. 제공한 구조는 이력 MLP, 관찰 분포 예측, replay, 탐색 규칙, 수치 거리 라우팅과 국소 잔차 셀이다. Track A의 승인 witness나 정답 ID는 사용하지 않았다. [실험 소스](https://drive.google.com/file/d/1p2RWk5yuL9AgTh_LlaO61GplBVsfjXie/view?usp=drivesdk)

- CPU 회귀 10 통과·2 CUDA 건너뜀. 등록 실험 48/48 완료. 모델/환경 시드 137/2101, 271/3301, 389/4901. 매 실행 1,024개 온라인 전이, 합계 49,152개, 외부 라벨 0개. 48개 재실행에서 경험 해시·학습 곡선·Final/Transfer·Live 세포·활성화 집계가 일치했다. step 181에서 실제 프로세스 중단·복구도 수행했다. [CPU 원시 결과](https://drive.google.com/file/d/1MQfio6XAQzMOf5pVImqRHNTYAU5Blss0/view?usp=drivesdk)
- 세포 0개로 시작. 제안 142건 중 신규 승인 44건, Revision 승인 32건, 거절 66건. 실제 행동 예측에 쓰인 세포 41개, 활성화 5,218건. 행동 경로 49,152/49,152, 세포별 근거 연결 6,117/6,117. [Concept Formation Trace 분석](https://drive.google.com/file/d/1MNaCM_sghUJkYVaExqGm3Htu2f1RzdAM/view?usp=drivesdk)
- 셀 제거로 실제 다음 행동과 관찰이 바뀐 셀×상태 비교 192/1,205건. 라우팅 강제 변경으로 E0에서 2건. Final에서 제거하면 오차가 커진 셀 33/44개, 계수 변경 Transfer에서 38/44개. 나머지에서는 제거가 유리했다. 0계수 교체 시 로그가 예측한 본체 출력과 최대 절대 차이 0. 계산 경로에 대한 검증이다.
- E1 비세포에서 Prediction Error 탐색의 잡음 행동 비중 69.8%, Learning Progress 14.5%, Random 19.9%. Final MSE는 .07267, .06183, .06126. E0 동일 경험의 세포 우회에서 세포 실험군 평균 MSE는 모두 악화됐다. E1 Learning Progress 세포군의 평균 MSE는 세포 우회 시 개선됐다. [연구 분석](https://drive.google.com/file/d/1zu8pqUW3_C6Y9qzls7aanPABDnwA6eop/view?usp=drivesdk)
- Kaggle Tesla T4×2, 실험 48/48 완료, 워커당 회귀 12 통과, step 181 복원 확인. GPU 온라인 전이 49,152개. 노트북 자동 업로드는 `KAGGLE_SECRET_UNAVAILABLE`. 인증 Drive API로 별도 보존 후 이름·크기·부모·MD5 확인. SHA-256 `83c84e56a63ddb8101eee46661630ec4bc6011615e25d65ed6c3518fc9b0a74f`. [GPU 결과](https://drive.google.com/file/d/1J2wQZVF2-cvh0pmRLZodg7U2fH2LQ5vu/view?usp=drivesdk) · [Kaggle 실행](https://www.kaggle.com/code/terryterry9/protomind-track-b-origin-v01-t4x2/versions/2)

**범위** · 세포는 행동 조건부 잔차 보정 가설이다. 개입의 범위는 단일 스텝, 두 합성 환경 가족, 세 시드와 변형 계수다. 세포의 활성화·전이·선택 민감도와 일반 의미 개념 형성 및 장기 행동 이득은 별도 평가 대상이다. Hold별 고정 중심 대조는 적합 계수와 행 수를 맞췄다. 전체 학습 중 고정 전문가와의 용량·계산 일치 비교는 후속 실험이다.

**다음 가설** · 탐색 정책의 이동 창 진전 추정치를 고정 독립 프로브와 비교한다. 경로 지원·용량·계산을 통제한 고정 전문가와 동적 세포를 독립 환경 변화에서 비교한다.

[공식 Track B 산출물](https://drive.google.com/drive/folders/1h26OEu_xXRcRhk0FsQLwY2xrhwGu8PQ6) · [검증 보고서](https://drive.google.com/file/d/1ob-qRedmB1U703NBloBmnqAUV4cFW-Dx/view?usp=drivesdk)
