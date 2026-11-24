
# Continuous CPU — 합산 마감 복구 개발

운영 SHA `1d9465c28b70e0e84b224202130521eb5edaf9fd`, `cc-4d8c5e2aeb3f / WAIT_RESOURCE / REMOTE_REPLAY_VERIFICATION`, ResearchMemory revision 194를 재확인했다. 공급자 COMPLETE와 별도로 기존 Primary의 자식 결과는 검증되고 Replay 실패 봉투는 `COMBINED_WALL_DEADLINE`으로 검증됐다. 같은 입력·소스·하네스·런타임, Primary/Replay 한도 45.000초/33.328초다. v1의 환경 준비와 실제 자식 실행 시간을 나눠 입증할 기록은 여전히 없다.

격리 모의 코드에서 준비 wall/CPU와 실행 wall/CPU를 따로 기록하고, 단일 절대 마감에서 체크포인트 유보를 먼저 뺀 뒤 다음 단위에 남은 예산을 배정했다. 시간 초과 결과는 승인하지 않고 이미 봉인한 단위를 복구했다. 실제 짧은 부하와 가짜 시계 회귀를 사용했고 기존 경로 3건 + 새 회귀 3건, 총 6건이 통과했다. 이 개발 시제품은 협력적으로 시간 예산을 전달하고 초과한 결과를 폐기한다. 운영 자식 프로세스 강제 중단과 원격 복구를 시험하지 않았다. 초기화 시간·작업 시간 분리 영수증과 재개 예시는 `evidence/operations_recovery.json`에 있다.

운영 생성·예약·제출 쓰기는 0이다. 감사의 두 시점에서 전체 리스 수에는 타 연구 트랙의 해제 기록이 추가됐고, 정식 원격 제출 intent와 현재 사이클 영수증은 같았다. 타 트랙의 자연 실행을 중단하지 않았다. 운영 재개는 검증된 같은 버전의 Replay와 과학적 동일성을 확보하거나 별도 결정이 이뤄질 때까지 `BLOCKED_NO_VERIFIED_REPLAY`다.
