# PM-ASTRA Research 006 · SRPD OFFICIAL V3

2026-11-30 KST

## 1. 연구 진행 상태 및 공학 판정

64환경 패키지, CPU 노트북, 기존 세션 단일 셀, 승인 도구 및 감사 증거를 구축했다. 배포 노트북은 VERIFY, 승인 SHA는 None이다. 신규 공식 실험은 NOT_EXECUTED다. 범용 재현성은 CROSS_RUNTIME_HOLD다. 원본 QUALIFY 승인 파일 재해싱과 V3 독립 감사는 미완료 항목으로 보고한다.

## 2. 계승한 GitHub HEAD

작업 시작 때 원격 `research/protomind-next` HEAD는 `e93048f278c9e878f9c4b3ee4215ad248e787217`였다. 직전 ChatGPT 계승 감사는 `e667ef98b9bea22137ae89e7912389030057e120`이다. [V2 릴리스](https://github.com/9terry-student/ProtoMind-Growth/commit/e93048f278c9e878f9c4b3ee4215ad248e787217), [이전 감사](https://github.com/9terry-student/ProtoMind-Growth/commit/e667ef98b9bea22137ae89e7912389030057e120).

## 3. 사용자 승인 범위

AMD-1 채택, 전향 DEV 64환경 연구 및 구현, 독립 감사 이후 기술 승인을 승인 범위로 기록했다. OFFICIAL 기술 승인 파일, nonce 공개, 신규 환경 및 독립 확인 집합 접근은 이번 구현 작업의 범위 밖이다.

## 4. 실제 QUALIFY 증거 검증

원본 ZIP 228개 member 및 CRC, 11/11 PASS, Golden 두 반복의 6/6 BIT_EXACT, source 28/28, NPZ 18쌍 바이트 동일 및 비교 배열 1,662개, job worker 지문 12/12, 두 Q5 원장 6,154건과 Ed25519 서명 3,072개를 검증했다. Q6는 18/18 PASS이고, Q2·Q3·Q4의 동결 허용오차는 각각 1e-10·1e-12·1e-12다. R41 ZIP 전체 및 동결 A 상태도 SHA를 다시 계산했다. 이 항목은 실제 Kaggle 산출물의 오프라인 검증이다. 상세는 자격 감사 문서와 JSON에 있다.

## 5. TAU 입력 전달 동등성

동결 48개 NPZ를 원본 ZIP과 별도 확보한 추출본에서 각각 해싱했다. 추출본으로 만든 ZIP SHA는 `2302689f7ed90621bb6b70aee6fa6188d5b62f273d4253875209a01524e97f83`이다. 원본 QUALIFY의 `original_tau_zip_verified=false`와 원본 상태를 보존했다.

## 6. V2/V3 자격 계승

V2 패키지 등록 파일 99개는 바이트 단위로 동일하다. V3 매니페스트, 이전 자격 기록, TAU 전달 범위, 변경 파일과 과학 영향, AMD-1 채택 및 이전 감사 근거를 inheritance 기록에 결합했다. 후속 독립 감사의 정확한 SHA와 PASS가 기술 승인 조건이다.

## 7. 변경 파일 및 이유

V3 overlay가 자격/승인, 파일 탐색, 실행·재개, Linux 자원 감시, 패키징 및 자격 원시 증거 재검증을 구현한다. 기존 V2 등록 파일을 보존하고 신규 overlay와 연구 증거 매니페스트를 추가했다. 패키지 변경 전체는 `SRPD_V2_TO_V3_SOURCE.diff`와 inheritance 기록에 있다.

## 8. AMD-1 적용

공식 진입점은 V2 통계 코드의 AMD1 binding을 사용한다. b·c·d 각각 W1/W2에서 기여 환경이 4개 미만이면 NOT_EVALUABLE이다. 기존 GR04 판정, 기여 환경 수, cell 상태, Sham 보조 조건 및 UPDATE_VALUE_CLAIM을 병행 기록한다.

## 9. 과학 계약 유지

환경·lane·probe·arm·모델·τ_z·δ 및 검정 절차를 유지했다. 해석 범위는 장기 연구 질문 중 경험 기반의 선택적 재사용이다. Sham 대비 H2는 Y·행동 정보·통제변량의 공동 효과를 다룬다.

## 10. 승인 및 root 게이트

사용자 기술 승인 SHA와 이전 QUALIFY 승인 원본, nonce commitment, 패키지/자격/감사/inheritance, worker fingerprint, 입력 및 자원 계획이 통과한 후에만 root manifest를 만들 수 있다. V2 seed material은 V2 digest와 고정 자격 파일 SHA를 그대로 쓴다. 재개는 원자적으로 저장한 root manifest를 인증하고 결정론적 도출 집합과 일치하는지 확인한다.

## 11. 회귀 시험과 실패 이력

Linux 회귀 시험 64건과 실제 입력을 사용한 Kaggle 모의 실행 2건을 통과했다. 원시 증거와 시험 결과는 테스트 ZIP과 증거 매니페스트에 기록했다. 초기 감사 스크립트가 Golden 조정 프로세스의 지문 자료형과 worker 지문을 혼동했고, Windows ZIP 작성 메타데이터가 canonical TAU의 해시를 바꿨다. 해당 실패 로그를 보존하고 스키마와 ZIP 발신 시스템 필드를 수정했다.

## 12. Kaggle 입력 대응

working, Dataset, 추가 경로를 파일마다 탐색한다. ZIP·BIN·분할 파일을 크기와 SHA로 확인하고 TAU 48개 추출본을 재구성한다. QUALIFY가 추출 상태이면 필요한 원본 member를 검증하고 컨테이너 미검증을 기록한다.

## 13. 예산 및 복구

Q5 기반 선형 추정은 18.7168 CPU-h와 4 worker 기준 4.6792 wall-h다. 실제 공식 소요 시간은 아직 측정하지 않았다. 실행 계획은 CPU affinity·quota·가용 메모리를 확인한다. 누적 예산, process group과 자식 종료 CPU 회수, 결과 아카이브 여유, 실패 사유, 원자 checkpoint 및 완료 환경 검증을 기록한다. root 생성 이후의 재개에서 누적 예산 또는 shard 계획이 누락되거나 이미 실행한 환경의 전이 예약 기록이 누락되면 HOLD로 중단한다.

## 14. 이번 개발 작업 카운터

신규 공식 root 0, 신규 공식 probe 0, 독립 확인 집합 접근 0, 훈련 0, optimizer.step 0, 공식 64환경 실행 0.

## 15. 패키지 SHA와 게시 위치

`SHA256SUMS.txt`와 `V3_PACKAGE_IDENTITIES.json`에 ZIP과 매니페스트의 SHA를 기록했다. [GitHub V3](https://github.com/9terry-student/ProtoMind-Growth/tree/research/protomind-next/docs/protomind-next/rev4-unified/selective-reuse/nske/srpd-v3), [Drive V3 릴리스](https://drive.google.com/drive/folders/1xb761dBqGXZuEQJ9vTw3R8tqNlzBW5iE).

## 16. 실제 실행 방법

CPU, Internet Off 상태에서 Dataset을 연결하고 VERIFY를 실행한다. V3 독립 감사와 원본 QUALIFY 승인 재확인 이후 승인 도구를 로컬에서 실행하고, 새 OFFICIAL 승인 SHA를 넣어 단계 설정을 바꾼다. 절차와 재개 흐름은 사용 안내서에 있다.

## 17. 미해결 사항과 위험

이전 QUALIFY 승인 SHA 및 nonce commitment의 기록 결합을 확인했다. 이전 승인 JSON 자체는 발급·실행의 입력이며 이 작업에서 원본 SHA를 재계산하지 못했다. V3 독립 감사와 신규 공식 결과가 남아 있다. 하나의 고정 Kaggle worker 지문에 대한 자격이다. Kaggle가 상태 볼륨을 잃기 전에 정상 중단이나 내보내기가 불가능하면 새 세션에 옮길 checkpoint bundle이 없을 수 있다.

## 18. ChatGPT 독립 감사 제출 자료

패키지 ZIP·SHA, 노트북 및 단일 셀, V2→V3 diff, 두 연구 계약, AMD-1 채택·inheritance·감사 템플릿, 원본 QUALIFY ZIP과 Auto Input, 재검증 코드·원시 로그 및 테스트 ZIP을 제공한다. 독립 감사자는 그 파일 SHA를 고정하고 최종 V3의 게이트와 재개 경로를 확인할 수 있다.
