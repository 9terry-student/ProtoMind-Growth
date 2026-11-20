# 재검증 복구 절차

이 ZIP의 범위는 합성 계약과 이미 공개된 개발 체크포인트, 그리고 공식 원장의 읽기 전용 관측 영수증이다. 공식 실행 작업자가 이용하는 데이터베이스와 새 분할 자료는 포함하지 않는다.

1. ZIP 밖의 게시 영수증에 있는 SHA-256을 재다운로드 파일에 대조한다. 이어 `python -m cycle15_causal.package <zip> --restore <새_폴더>`로 내부 멤버를 검사하고 복원한다.
2. 복원된 폴더에서 `historical/prior-authenticated-readback.zip`의 SHA-256을 `evidence/c15_causal/FROZEN_INPUTS.json`에 대조한다. 그 ZIP의 `historical/candidate3-prior-readback.zip`을 별도의 로컬 파일로 꺼낸다. Candidate 3 파일의 해시·내부 멤버는 Track A 재연 명령이 다시 검사한다.
3. 복원된 루트에서 `python -m cycle15_residual_a.late_completion <Candidate3.zip> <새_A_JSON>`을 실행한다. Track B 재채점은 `python -m cycle15_followup_b.routing_audit historical/prior-authenticated-readback.zip <새_B_JSON>`으로 실행한다. 두 JSON 값은 각각 `evidence/c15_residual_a/LATE_COMPLETION_RECHECK.json`과 `evidence/c15_followup_b/ROUTING_AUDIT.json`과 일치해야 한다.
4. Windows에서 새 임시 폴더를 준비하고 Track A 160초 실측의 기존 검사를 실행하려면 `evidence/c15_residual_a/LIMIT_CPU_RECHECK.json`과 `LIMIT_WALL_RECHECK.json`을 각각 그 폴더 아래 `cpu/METER.json`, `wall/METER.json`으로 복사한다. `C15_JOB_LIMIT_RECEIPTS` 환경 변수를 해당 임시 폴더로 두고 `python -m pytest -q cycle15_residual_a cycle15_causal/test_infrastructure.py`를 실행한다. 이 절차는 장시간 실측 영수증에 대한 검사를 반복한다. 새 실측이 필요하면 각기 비어 있는 출력 경로를 지정해 `python -m cycle15_residual_a.windows_job <새_경로> cpu_limit` 및 `wall_limit`를 별도로 실행한다.
5. Track B 단위 테스트는 `python -m pytest -q cycle15_followup_b`로 실행한다. 새 개발 세계와 공식 세계를 생성하는 명령은 이 복구 절차에 없다.
