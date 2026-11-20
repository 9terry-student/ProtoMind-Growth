# Cycle 15 V2 잔여 무결성 재검증

공식 상태는 `LOCK_PENDING`, 고정 Candidate 3 합성 판정은 `VALID_REJECT`다. 합성 경계 계약과 신규 영수증은 고정 후보를 변경하지 않는다.

| 항목 | 상태 | 검증 범위 |
| --- | --- | --- |
| A1 | 합성 계약 해결 | 주 추정량 11개, 보조 대비 36개 및 일곱 상태 우선순위. 실제 보관 합성 파일로 지연 완료 발견을 재연했다. |
| A2 | 부분 해결 | 감독자 매니페스트와 독립 핀, 로컬 임시 Ed25519 서명, 제한된 작업 디렉터리 및 역할 API를 검증했다. 실제 외부 키·감사자 저장소·OS 계정 ACL은 입증 대기다. |
| A3 | 부분 해결 | Windows Job에서 정상·강제 종료와 CPU·경과 160초를 별도 실측했다. 외부 guardian이 사라진 경우의 영속 CPU, 공식 브로커·네이티브 전체 경로 및 영수증·DB의 원자적 정합성은 입증 대기다. |
| A4 | `BLOCKED_EXTERNAL_CUSTODY` | 공식 지정 권한을 가진 외부 주체가 수탁 계정·키를 승인해야 한다. 지정된 수탁자가 전체 사용 목록을 검증하고 개발·확인·독립 재현 분할을 봉인하며, 승인 영수증의 공개 순서를 통제해야 한다. |

경계 사건의 판정과 의존성은 [합성 상태 표](../evidence/c15_residual_a/PROPAGATION.json)에 있다. `full_post_A`의 기존 세계별 `VALID_PASS`는 계산에 사용할 수 있는 세계 값의 상태다. 개별 세계 성능 문턱은 정의되지 않았다. 다섯 세계 평균 0.416036은 묶음 문턱 0.80에 미달했다.

보관된 합성 INTENT만 있는 첫 관측은 `UNKNOWN_OUTCOME`, 완료 자료가 있고 외부 계측이 없는 중간 관측은 `INDETERMINATE_MEASUREMENT`였다. 별도 핀에 맞는 외부 계측까지 제공한 뒤 원래 `VALID_REJECT`를 복원했다. INTENT, 외부 계측 영수증, 완료 영수증, 체크포인트의 독립 바이트 변경을 각각 `INTEGRITY_FAILURE`로 거부했다. 최초 관측을 보존했으며 이 재연에서 실행한 후보 작업자는 0개다. [지연 완료 재연 영수증](../evidence/c15_residual_a/LATE_COMPLETION_RECHECK.json)

CPU 상한 실측은 160.046875 CPU초와 40.220497초 경과, 경과 상한 실측은 1.625 CPU초와 종료 표본 기준 160.016790초 경과였다. 각 실행에서 해당 경계만 넘었고 두 Job의 최종 활성 프로세스 수는 0이었다. 폴링·종료에서 소량의 초과가 관측됐다. 독립적으로 완료가 확인된 계측 유실 사례의 전체 CPU는 null이다. 감독자 사망으로 계측과 완료 영수증이 모두 없으면 실행 귀결은 `UNKNOWN_OUTCOME`이다. 같은 INTENT 재실행은 거부했다. [CPU 실측](../evidence/c15_residual_a/LIMIT_CPU_RECHECK.json) · [경과 실측](../evidence/c15_residual_a/LIMIT_WALL_RECHECK.json) · [Track A 테스트](../evidence/c15_residual_a/TESTS_RECHECK.xml)
