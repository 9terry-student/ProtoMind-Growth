# Research 006 · Unified Rev4 R4-1 원시 독립 감사

2026-11-28 KST. **원시 아카이브와 공식 공동 판정의 독립 재계산을 완료했다.** 144개 완료 작업 전부와 원시 기록을 읽었으며, 사전 등록 C1–C5 및 비열등성·절제 기준으로 공식 **R41_GATE_FAILED_HOLD_R42**가 재현됐다. 앞선 R41_METADATA_CONSISTENT_RAW_AUDIT_PENDING은 메타데이터 단계의 역사 기록이다. 기존 Rev31의 W1 성공·W2 실패, R40 및 QR 보완 기록을 각각 유지한다. R4-2 HOLD · 독립 확증 NOT_EXECUTED. 새 root 생성·접근 및 모델 재훈련 0회.

## 1. 원본 및 동결 근거

- 사용자 로컬 원본 PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip은 1,051,736,820 bytes이며 SHA-256은 0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e다. 제공된 3개 조각을 순서대로 스트리밍해 동일 SHA-256을 얻었다. 개별 조각도 제공 매니페스트와 일치했다. ZIP 매니페스트의 2,111개 파일을 전량 검증했다.
- 승인 Kaggle notebook을 직접 실행하지 않고 AST의 내장 소스 ZIP과 승인 JSON 리터럴을 추출했다. Notebook SHA 73818cf2…와 소스 ZIP SHA 248f1bff…가 승인 원장과 일치했다. 결과 ZIP 내부 소스 29/29가 notebook 내장 파일과 바이트 일치했다. 승인 JSON SHA 1b85f9fd…도 일치했다. [공식 승인과 실행 경계](https://github.com/9terry-student/ProtoMind-Growth/blob/1b99ae0e60ba7507081e5ec2769065a75aeb97c3d/docs/protomind-next/rev4-unified/PM_ASTRA_NEXT_REV4_R41_OFFICIAL_DEV_APPROVAL_KO.md)
- 소스 매니페스트 SHA daadbf95f41461db572c0342a0a3fcaa9e4f2827c46430e8b9935d350542a873와 환경 JSON 정규 직렬화 SHA 1b8411e0222c4d441b2c954f27f816ba433749612b6164bd55fdfdefa98f6090를 독립 재계산했다. 둘 다 승인·실행 계획·COMPLETED의 모든 identity에 일치한다. 기록 환경은 CPU FP64, PyTorch 2.11.0+cpu, NumPy 2.1.3, SciPy 1.16.3이었다. 감사 Linux의 PyTorch는 2.10.0+cpu였고 NumPy·SciPy 버전을 동결 환경에 맞췄다. 최초 Windows 재생성에서 배치 해시가 달랐고 환경을 맞춘 뒤 1,280/1,280 일치했다.
- 이번에 로컬 1.05GB 원본을 재업로드하지 않았다. 새 감사 원장·코드·기제 진단 원시 배열을 별도 Git/Drive에 보존했다. 원본의 재조립 방법과 해시는 재현 인계에 포함한다. [동결 DEV 계약](https://github.com/9terry-student/ProtoMind-Growth/blob/824a4a67ddae1a53f115e74a47186599454d4ff9/docs/protomind-next/rev4-unified/PM_ASTRA_NEXT_REV4_UNIFIED_DEV_CONTRACT_KO.md) · [이전 메타데이터 원장](https://github.com/9terry-student/ProtoMind-Growth/blob/596e7942991a65fa0f6cb8c7d31b96a85a8a2490/docs/protomind-next/rev4-unified/PM_ASTRA_NEXT_REV4_R41_DEV_METADATA_AUDIT_KO.md)

## 2. 독립 검산

| 확인 범위 | 결과 |
|---|---|
| 작업·경험 | 144/144 identity, 창 로그 11,520개, 고유 사실 배치 1,280/1,280 byte-match. 6,635,520 factual transitions 및 privileged 추가 0 |
| 파일·상태 | 완료작업 파일 해시 1,888개, checkpoint 144개, 576개 평가 마일스톤. 각 마지막 θ는 w80_theta와 동일. optimizer tensor 유한 및 3,552 AdamW state 슬롯의 저장 step=80. RNG와 raw 로그를 읽었고 U/OpenLoop 및 K1Only/R 32쌍 비트 일치 |
| 관측·측정 | 전체 raw 채널 target·사실 y를 평가 파일과 대조. 세 구간 × 전체 마일스톤·개입에서 지표 4,166,400개 차이 0. 각 작업 마일스톤별 세대 AUC를 All/In-Support/OOD로 원장에 기록 |
| 게이지·개입 | 공동 경로 240, 단일분지 경로 288, 게이지 raw 묶음 224, 실제 게이지 변환 비교 960. 16/16 PASS. 효과 최대 4.20e-14, 로그밀도 4.20e-13, AUC 6.08e-16, 영 부모 로그밀도 3.70e-13. 기록된 exact-zero 규약과 저장 Restore 배열은 0 |
| 독립 bootstrap | NumPy PCG64 20261127, root 쌍대 100,000번. 계약 분자·분모·구간 및 wins를 직접 재계산. 원장 CI·평균·쌍대차이의 최대 재계산 차 2.78e-17 |

엄격한 로그밀도·효과·AUC 및 영 부모 기준은 1e-12로 유지했다. raw가 있는 항목은 저장별 행 차를 계산했다. 미래 교란·strict-null·삭제·직렬화의 전수 검증은 기록된 비교 결과와 무결성 대조의 범위다. 모든 모델·모든 평가 경로에 대한 전체 FP64 전방 재실행과 optimizer 궤적 재실행은 수행하지 않았다. 환경 digest는 기록된 실행 정체성을 증명하며, 기록 바깥의 서비스 런타임 동작을 독립 증명하지는 않는다.

C1의 분모는 같은 root·세대·T24에서 probe 및 law를 동일 가중한 평가 기대효과 (Δ*)²의 평균이다. B006은 별도 실제 comparator다. W1 계약은 root 평균 MSE의 비율과 B006 평균을 세대별로 판정한다. W2는 24 root×gen 각각에 비율과 B006 조건을 적용한다. W2 U는 두 조건 모두 24/24이고 B는 비율 21/24 및 B006 우세 23/24다. 비율 실패 세 곳은 root276008 G1–G3이다.

## 3. 공식 판정

- W1 C1 U/B, C3 aligned/opposite 각 8/8, C4b와 C5 모두 8/8. 비열등성 단측 95% 상한 G1 −.00452263, G2 +.00193578, G3 +.00335228. G1 PASS, G2/G3 FAIL. 이 판정은 실질 열등성을 확정하지 않는다.
- W2 C3 aligned 4/8, Δ −.00094133, CI [−.01106839,+.00777327], opposite 5/8, Δ −.00187315, CI [−.00924221,+.00600129]. 둘 다 FAIL. C4b는 Unrelated 5/8만 FAIL. 동결 C5 네 대조는 모두 PASS. W2 U 대 K1Only/OpenLoop 6개 절제 비교는 모두 8/8 PASS.
- K2Only 우위는 Research 006 기제 질문이다. 기존 공동 실패 판정에 사후로 추가되는 게이트는 없다.

## 4. 시간 역전과 재개

12개 worker 로그는 4-worker 시작의 세 차례 흔적을 담는다. 첫 시작 11월 28일 약 02:23:42 KST에서 9개가 COMPLETE였고 4개 로그가 KeyboardInterrupt로 끝났다. 두 번째 약 03:46:56 KST에서 남은 135개를 COMPLETE로 기록했고 선행 9개를 COMPLETE_ALREADY로 확인했다. 세 번째 약 13:49:44 KST는 144개 COMPLETE_ALREADY였다. 저장된 종료 배열은 마지막 실행의 0/0/0/0이며, 학습 도중의 첫 중단이 없었다는 뜻으로 사용하지 않는다.

시간 역전 세 작업은 W1 276001 NoSmooth (47.08 vs 누적 356.85초), 276002 NoSmooth (111.56 vs 299.69초), 276003 Blocked (129.91 vs 231.22초)다. 각 작업은 처음 중단된 해당 worker의 사전 동결 순서상 다음 미완 작업과 정확히 일치한다. 소스는 optimizer·RNG·log·train_seconds를 체크포인트에서 복원하고, elapsed_seconds_this_process는 현재 run_job 입구에서 다시 잰다. 후속 COMPLETE 및 최종 80창 원장은 재개 경로와 정합적이다. 초기 체크포인트가 완료 후 덮어써졌고 ZIP 멤버 시각이 공통값이어서 정확한 중단 창과 복구되지 않은 in-flight 계산량은 식별할 수 없다. 세 행만으로 실행 무효 또는 누적 시계의 wall-time 정확성을 결론내리지 않는다. 보고된 누적 train의 합과 마지막 프로세스 elapsed의 합은 서로 다른 집계다.
