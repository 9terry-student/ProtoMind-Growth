
# 별도 운영 장애 — Continuous CPU Remote Replay

운영 브랜치 `research/antigravity-autonomous`의 확인 HEAD는 `1d9465c28b70e0e84b224202130521eb5edaf9fd`다. 정식 상태는 `cc-4d8c5e2aeb3f`, `WAIT_RESOURCE / REMOTE_REPLAY_VERIFICATION`, ResearchMemory revision 194다. 해당 원격 제출의 버전 상태에 표시되는 `COMPLETE`는 호스트 작업 종료를 뜻한다.

원격 Primary는 attempt 2에서 자식 실행 종료 코드 0, wall 11.672초, CPU 11.092초가 확인됐다. Replay v1의 공식 진단은 `REMOTE_WORKER_DID_NOT_VERIFY`, `experiment`, `TimeoutError`, `time_budget`이다. 진단문은 시간 또는 진행 제한 초과로 묶어 기록한다. 어떤 watchdog 조건이 먼저 발생했는지는 `UNVERIFIED`다. Replay에는 검증된 자식 실행과 결과 해시가 없고, 커서에 Replay 및 사이클 검증 영수증이 없다.

재개 여부에 필요한 기존 증거는 지정 replay 버전의 작업 ID, 봉인 입력·소스·하네스·런타임 계약 일치, 자식 실행 검증 및 Primary와의 과학 결과 일치다. 기존 제출에서 이 증거를 확보할 수 없으면 별도 운영 결정이 필요하다. 이번 감사에서 운영 상태 변경과 새 제출은 0건이다.

보호 대상 및 비교 범위는 `evidence/operations.json`에 기록했다. 01c5 개발 결과는 운영 장애의 해소 근거로 사용되지 않는다.
