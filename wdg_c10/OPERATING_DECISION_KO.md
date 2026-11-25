# 운영 재개 결정을 위한 기록

01c6–01c8의 합성 복구와 01c9 운영 결정을 유지한다. 검증된 v1 Replay가 없는 상태에서 재개 기준을 충족하지 않았다. 기존 중단은 `cc-4d8c5e2aeb3f`, WAIT_RESOURCE / REMOTE_REPLAY_VERIFICATION, ResearchMemory revision 194이며, 이번 관측은 evidence/operations.json에 보존한다.

실제 재개를 검토하려면 별도 사용 권한, v1 영수증 존치, 새 Replay 계약의 고유 실행 ID, 준비·실행·종료 전체 wall/CPU 상한, 체크포인트 해시와 복구 순서, 원자적 중복 방지 및 Primary와의 과학 동등성 검증이 필요하다. 제어 변경 이전에 전부 읽기 전용으로 확증해야 한다. 운영 재제출·병합·보류 해제·합성 재실행은 0이다.
