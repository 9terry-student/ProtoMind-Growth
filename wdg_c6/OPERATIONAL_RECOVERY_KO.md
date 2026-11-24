
# Continuous CPU 운영 장애 읽기 전용 복구 개발

공식 HEAD `1d9465c28b70e0e84b224202130521eb5edaf9fd`와 `cc-4d8c5e2aeb3f / WAIT_RESOURCE / REMOTE_REPLAY_VERIFICATION`는 그대로다. `evidence/recovery.json`에 있는 실제 세 제출의 스크립트·메타데이터 해시 및 frozen package, provider job/version, 수신 결과를 기존 검증기로 읽기 전용 대조했다. attempt-2 Primary v1은 자식 종료 0, wall 11.672초, CPU 11.092초, 승인된 결과 해시가 있다. Replay v1에는 검증된 자식 종료 또는 성공 결과 영수증이 없다. 같은 작업 버전의 호스트 COMPLETE는 종료 신호다.

새로 확인한 장애 원인은 **합산 wall 마감 초과**다. Replay 패키지에 들어 있는 runner의 원래 오류 조합과 빈 stderr tail로 구성한 `TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:combined budget exhausted:`의 SHA-256이 실제 실패 영수증의 evidence SHA와 일치했다. Primary/Replay의 input·source·harness·runtime은 동일했고 패키지 compute budget은 **45.000초 / 33.328초**였다. pinned 커널은 초기 start에 패키지 한도를 더해 deadline을 넘긴다. 이는 시작·환경 준비와 실제 실험의 시간을 합산한다. 어느 구간이 얼마나 소비됐는지와 CPU/호스트 정체의 기여는 검증할 원시 evidence가 없어 `UNVERIFIED`다.

읽기 전용 복구 검사기 `recovery_probe.py`는 동일 job과 버전, no-resubmit 서약, CPU 계약, 패키지 및 기존 검증기만 사용한다. 실패 영수증은 그대로 보류하며 성공 검증 결과도 별도 Primary/Replay parity를 기다린다. 세 합성 회귀, 고정 마감 메시지 검증과 기존 stall 및 중복 제출 방지 회귀를 수행했다. 합성 테스트는 실제 Kaggle 부하의 재현이 아니다. 수신한 v1 캐시에는 사용 가능한 Replay 성공이 없다. 안전하게 복구하려면 기존 동일 버전에서 검증된 결과를 추가로 확보하고 과학 결과 parity를 입증하거나 별도 승인 하에 재실행 정책을 결정해야 한다. 개발 기능은 운영에 설치하지 않았다.

ResearchMemory revision 194, 원장·커서·리스·예약·공식 E0·Cycle 15와 UNKNOWN_OUTCOME는 보호했다. 기존 제출 재등록, 보류 해제, 운영 CPU fallback, 유료 자원 사용은 0건이다.
