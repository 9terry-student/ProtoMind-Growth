# P18 독립 관측 검증 및 복구 판정

사이클은 `ag-b7be09d0b67a0573`, 조사 기준 커밋은 `6492cae5d0315a132dd8c1eaa78d6d6d7a72f543`이다. 공식 상태에 기록된 최초 오류는 `INTEGRITY_FAILURE:empirical_domain_missing_observation_verification:executor`다. 종전 계약은 Supervisor의 수치 대조 전에 Executor도 독립 관측을 완료했다고 보고해야 통과할 수 있었다.

Supervisor는 Executor의 사전 검증 상태와 Reviewer의 런타임 관측 주장을 구분한다. 실운영의 경험적 검증은 슬롯의 요청·응답과 세션, 서로 다른 코드와 하네스, 원시 입력과 시드 등록, 모든 관측·체크포인트 및 합산 실행 예산을 확인해야 한다. 검증을 통과한 사이클만 별도의 불변 성공 영수증을 생성하고 Critic으로 갈 수 있다. 이 검증기는 사전등록된 단일 탐색 세계 매핑을 지원한다. 다른 경험적 매핑은 해당 증거를 확인할 검증기가 준비될 때까지 차단된다.

## 저장된 증거에 대한 판정

- Executor 런타임의 원본 플래그는 `false`, Reviewer 런타임의 원본 플래그는 `true`다. 별도로 저장된 Reviewer 슬롯의 판정은 `REJECTED`다.
- Reviewer의 `Contracts.port_id`에는 Director의 `implementation` 문장이 통째로 전달됐다. 당시 슬롯 계약은 Director 구현 힌트도 금지했다. 새 연구 Reviewer 요청의 포트 ID는 가설 ID와 연산에서 도출한 불투명한 해시 식별자다. 전용 요청 빌더는 Director 구현·출력 지시와 내부 작업 기록을 제외하고, 디스패치와 검증에서 승인된 요청을 다시 계산한다.
- 24개 개발 시드의 주 실험·대조군에서 역할마다 96개 관측과 Executor의 96개 단위 체크포인트를 대조했다. Reviewer 체크포인트 두 개는 기준선 커밋과 모듈명의 논리적 참조를 기록한다. 합산 실행 시간은 7.817초이고 사전등록 상한은 60초다.
- 저장 관측으로 계산한 minimax 점수는 24/24, 비교군 점수는 5/24다. 사전등록 문턱은 17승, 관측은 19승·5무였으며 단측 정확 검정의 p값은 0.003305375576019287이다. 이는 보존 자료에 대한 검산 결과다. Reviewer 슬롯 판정과 요청 누출로 인해 공식 과학 판정은 보류된다. 가설의 후보 세계와 탐색 규칙은 외부 Director가 제공했다.
- [보류 영수증](INDEPENDENT_EMPIRICAL_VERIFICATION_HOLD.json)의 `independent_empirical_verification_confirmed`는 `false`다. 영수증 SHA-256은 `8828e3638c1d48b281384231f60222cb0e6885c237830afff0ac37e0a47b689c`다.
- 원본 실험 재실행은 0회다. Critic 호출 없이 공식 완료 14개와 ResearchMemory Revision 20을 확인했다. 두 Windows 연구 예약 작업은 Disabled 상태다. 기존 Cycle 15 V1의 과학적 보류, 두 승계 실패 증거 및 기존 원장을 보존했다.

## 별도 승계

보류 영수증, 당시 원장 오류 및 Director·Reviewer 슬롯을 검증하고 새 승계 ID를 결정한다. 승계는 이전 사이클의 문서와 역할 판정을 보존한다. 새 역할과 새 개발 시드를 사용하며, 기존 개발 시드와 공식 확인 시드는 할당 대상에서 제외한다. 별도 승계는 원래 사이클의 독립 검증 성공을 의미하지 않는다.

## 증거와 테스트

로컬 원본 보존 ZIP은 1,349개 파일을 담고 있으며 SHA-256은 `d26a8a721ae00f5a49e4524ef02db81b6c778d43f61ba7bd4c02090c10d50f57`다. 내부 목록 SHA-256은 `7c0f4a5f0269f1412ebade38775a3415b790579d13ffd85c0e9f36ec286af951`다. 원장 SHA-256 체인의 마지막 항목은 `3c96dd2f836674c3ea6528cd9fd52ff68546fdd91112345a47f9e4014d34ced1`이다.

현재 패키지와 보관된 v0.9 패키지가 각각 자체 테스트 모듈을 로드하도록 분리해 실행했다. 테스트 작업트리에 복사한 다섯 체크포인트는 고정 기준선 `a5c971381e0a0c7b96fd01cae72beb06d9ac5efa`에서 가져와 `evidence/v09/models.json`의 SHA-256과 대조했다. v0.5 공식 체크포인트 경로 세 곳에는 별도 보존 목록과 해시가 같은 바이트를 배치했다. Windows에서 실행한 v0.6 회귀는 테스트 전용 경로 설정으로 같은 고정 체크포인트를 읽었다. [현재 회귀 결과](regression.xml)와 [보관 v0.9 회귀 결과](archived-v09-regression.xml)를 참조한다.

전체 회귀는 306건 통과 및 환경 조건에 따른 9건 건너뜀으로 끝났다. 보관 v0.9 회귀 20건과 최종 P18 재검증 24건이 통과했다. 공식 승계 `ag-c475b793092854c5`를 원장에 기록했다. [승계 영수증](SCIENTIFIC_SUCCESSION.json)을 참조한다.

## 승계 결과

새 Director는 별도의 24개 개발 시드를 사용해 블라인드 독립 재현을 사전등록했다. 이전 개발 시드와 등록된 확인 시드는 겹치지 않는다. 새 Executor와 Reviewer가 각 96개 관측을 기록했다. 보충 파일을 실제 실행 기록의 해시와 대조하고 인코딩 전 관측을 검산했다. 두 프로그램의 실행 시간 합계는 7.818초이며 사전등록 상한은 30초다. 저장 증거로 `independent_empirical_verification_confirmed=true`를 확정했다. [승계 검증 영수증](INDEPENDENT_EMPIRICAL_VERIFICATION.json)을 참조한다.

정확 검정은 24개 중 20승으로 사전등록 문턱 17승을 넘었다. 단측 p값은 0.000771939754486084다. Critic은 외부에서 설계된 고정 세계에 대한 개발 검정으로 해석했다. 공식 원장 완료는 15개이며 ResearchMemory는 Revision 21이다. 원래 사이클과 승계의 Executor·Reviewer 프로그램 재실행은 각각 0회다. [사전등록 판정](DEVELOPMENT_DECISION.json), [Critic 판정](INTERPRETATION.json), [공식 기록](EXPERIMENT_RECORD.json)을 참조한다.

보충 파일 검증 수정 후 최종 전체 회귀는 310건 통과와 환경 조건에 따른 9건 건너뜀으로 끝났다. [최종 전체 회귀](final-regression.xml)와 [체크포인트 회귀](checkpoint-regression.xml)를 참조한다.
