# SRPD OFFICIAL V3 공식 실행 계약

2026-11-30 KST · PM-ASTRA Research 006

## 연구 범위와 지식의 출처

질문 1은 UPDATE 경험에 따른 검증 및 선택적 재사용이 선행 대조보다 TEST 위험을 낮추는지 판정한다. 재귀 학습과 잠재 상태 갱신은 질문 2·3이며, PM-OMEGA 통합은 세 질문의 실증과 최신 OMEGA 감사 이후 검토한다.

| 구분 | 적용 |
| --- | --- |
| HUMAN_SPECIFIED_PRIOR | W1/W2 설계, 후보 K1/K2/Mix, 공통 τ_z, 임계값, 7개 arm |
| EXTERNAL_RESEARCH_AGENT | 예측·검증·결정·시험·배포 알고리즘 구현 |
| PROTOMIND_CORE_GENERATED | 실행 중 허용된 관측 계층에서 형성되는 환경별 재사용 판단과 그 근거 |
| EVALUATOR_ONLY | TEST 이후 확정하는 위험, 참값 θ, 검출력 계층, 가설 판정 |

## 동결 설계

| 항목 | 값 |
| --- | --- |
| 환경 | W1 32 + W2 32, 모두 전향 DEV |
| lane | G=0,1,2 × 법칙 번호 0–15 |
| probe | UPDATE 0–31, DECISION 32–63, TEST 64–127. UPDATE 512개/환경·G |
| 물리 경험 | 64 × (1,152 support 전이 + 6,144 probe × 5 전이) = 2,039,808 고유 경험 전이 |
| 모델 은행 | 각 family별 동결 root 276001–276008 × T={4,8,12,16,24}, 사건당 40뷰 |
| NSKE | NSKE-3.1, α=.05, k=3, n_min=16, δ=.000625, 공통 τ_z=.10472840190589361 |
| 정책 | B, A frozen 전체 적합, Sham, Fixed(W1 Mix/W2 K2), BL1, Shadow, noCV |

모든 arm은 동일 사건과 계약상의 동일 ω를 쓴다. 세계·오라클·선택기·평가자의 분리와 TEST 봉인을 유지한다. 확정된 표본에 대한 결정론적 재생과 여러 모델 뷰의 동일 query 사용은 기존 연구의 고유 경험 정의를 따른다. 실제 CPU에는 이 재계산 비용을 포함한다. 원시 support/physics 함수 호출 수에 별도의 상한을 적용하는 해석은 독립 감사에서 확인할 사항이다.

## 통계 판정

PD-H1/H2/H3는 B와 A frozen/Sham/Fixed를 각각 r=.95/.98/1.00에서 대조한다. family 동일 가중, 환경 단위 추론 및 Holm 단측 α=.05를 유지한다. 반증은 r=1 반대 방향 검정을 거친다.

PD-H4(b, c, d)는 유해 승인 <.10, 유용 승인 >.50, 적절한 유보 >.90이며 단측 α=.0125를 사용한다. 환경별 선형화 (a_i-R_0n_i)와 family 층화 군집 bootstrap-t B=9,999를 적용하고 Welch-t와 보수적으로 결합한다. V2의 seed label을 그대로 쓴다. 보고용 family-balanced ratio는 family 가중 분자를 family 가중 분모로 나눈다.

AMD-1은 b, c, d 각각 어느 family든 n_i>0인 기여 환경이 4개 미만인 경우 해당 기준을 NOT_EVALUABLE로 둔다. 합격과 반증 모두 보류한다. 같은 원자료에서 GR04를 계산하고 차이가 난 기준의 이유와 family별 기여 수를 기록한다. 4라는 기준은 검정력 보장을 뜻하지 않는다.

통합 판정은 V2 분기 순서를 계승한다. 무결성 또는 완전성 검사를 먼저 시행한다. 완료된 양 family와 7개 arm이 모두 검증된 경우에만 CALIBRATION_FAILURE, ADAPTIVE_REUSE_SUPPORTED, REUSE_PROCEDURE_ONLY, SAFE_ABSTENTION_ONLY, TARGET_IMPROVEMENT_NOT_DEMONSTRATED 및 해당 대조 REFUTED 접미를 판정한다. H2가 정의하는 것은 실제 UPDATE와 Sham 사이의 Y·행동 정보·통제변량 공동 효과다. UPDATE_VALUE_CLAIM에는 H2와 H4의 지지 외에 Sham의 유용 승인율이 B보다 낮아야 한다.

## 자격 계승과 공식 root

원본 QUALIFY 상태는 QUALIFIED_EXTRACTED_TAU_PENDING_AUDIT로 보존한다. 이 실행에는 TAU 원본 ZIP 검증이 없었다. V3에서는 정확한 기존 기록과 동결 48개 NPZ의 전달 동등성만 계승 후보로 사용한다. V3 별도 감사의 PASS 및 기술 승인 SHA가 필요하다.

사용자 승인 SHA, 기존 QUALIFY 승인 원본의 SHA, 기존 nonce commitment와 reveal, V3 매니페스트, 자격 기록과 body, 독립 감사, inheritance, AMD-1, 실제 worker fingerprint 및 R41/TAU 증거를 모두 검증한다. 자원 계획 확정 후 V2의 `SRPD-V2-ROOTS|V2 package digest|original qualification-file SHA|committed nonce|counter`를 그대로 적용한다. 해시의 첫 8바이트 little-endian 값에 기존 modulo·범위·충돌 제거 규칙을 적용한다. W1 다음 W2 순서다. V3 패키지 digest는 승인 및 manifest 결합에만 들어간다. 재개 시 기존 manifest의 nonce 인증과 결정론적 도출 결과를 비교하고 동일 집합을 재사용한다.

## 예산 및 중단

24 CPU-h, 6 wall-h, 최대 8개 환경 worker, worker group RSS 4 GiB, 저장 32 GiB를 적용한다. 기본 계획은 측정으로 가용한 경우 4 worker로 고정한다. 동일 환경의 진행 기록과 완료 checkpoint를 보존하며, 누락 표본이나 실패 환경을 교체하지 않는다. root가 있는 상태의 재개에는 원래 shard 계획, 누적 예산 원장 및 실행 환경별 전이 예약 기록이 필요하다. 예산 또는 무결성 중단 시 HOLD와 재개 자료를 내보낸다. 부분 증거에서 가설 판정을 생성하지 않는다.

계승 문서 [SRPD 최종 과학 계약](https://drive.google.com/file/d/18m0JOnz9BhMesgnwp8ZNMkd2kpWydaPN/view), [통계 계약 및 AMD-1](https://drive.google.com/file/d/1LbZpPAcFfhDEVdMGLScaVY9bJi0FoRNd/view), [정보 경계](https://drive.google.com/file/d/1CS7bq7Fr2Prt3Kao6K-VmXBknoPIzT7n/view), [GR-04](https://github.com/9terry-student/ProtoMind-Growth/blob/e93048f278c9e878f9c4b3ee4215ad248e787217/docs/protomind-next/rev4-unified/selective-reuse/nske/golden-release-r4/GR_04_SR_PROSPECTIVE_DEV_CONTRACT_AMENDMENT_KO.md).
