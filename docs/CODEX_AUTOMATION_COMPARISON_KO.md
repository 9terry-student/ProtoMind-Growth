# ProtoMind와 ContraMamba 자동화 비교

2026-11-19 KST. 비교 기준은 ProtoMind 연구 브랜치의 로컬·원격 `1269033e01443f112b1ff329ef614ebf5aeb06d6`이다. ContraMamba 원격 main은 `ca1419603f397aaf4e157504c15b58cb403377de`, 로컬 소스 트리는 기존 변경이 있는 `202e3e9586c257ee82a96aa57ded46369111ac9e`다. 연속 실행의 실물은 별도 설치본 `autonomous-loop-v1-20261111-r3-final`이다.

| 기능 | 분류 | 실제 설치 소스와 실행 근거 |
| --- | --- | --- |
| Director·Executor·Reviewer·Critic | ProtoMind에 이미 구현·검증됨 | CM `continuous_loop.py`의 Director·Executor·독립 P6·해석. PM `roles.py`의 분리 슬롯과 기존 합성 4세션 영수증. |
| CLI와 역할별 세션 | ProtoMind에 이미 구현·검증됨 | CM `continuous_sdk.mjs`, `C:/cm-codex-orchestrator/src/research-runner.mjs`의 SDK. PM `codex_orchestrator.py`의 CLI JSON 이벤트, 독립 UUID, 응답·사용량 해시. |
| 포함 할당량 | ContraMamba에 존재하지만 ProtoMind Codex 진입점에 누락 | CM `continuous_quota.py`, `CONTINUOUS_SUPERVISOR.ps1`은 공급자 초기화 시각을 저장해 무조회 대기. PM은 `quota.py`에 계획 계산기가 있으나 CLI 진입점에서 예외 문자열로만 전달. |
| 종료·재부팅 복구 | 구현됐지만 검증 부족 | CM의 원본 실패·슬롯 보존, 전달 누락 및 재개 증거와 로그인 예약 작업. PM의 완료 이벤트·CPU 영수증 복구 및 미확정 차단. 현재 PC 재부팅과 지속 서비스 수명은 별도 검증 필요. |
| 중복 명령·실험 | 구현됐지만 검증 부족 | CM의 소비된 슬롯과 후속 요청 중복 제거. PM의 INTENT, 역할 제출 검증, CPU 영수증, 가설 지문, 로컬 claim과 선택적 GitHub CAS. 슬롯 제출과 재개의 연구 루트 바인딩을 보강. |
| SQLite 원장·해시 체인 | ProtoMind에 이미 구현·검증됨 | CM `loop_ledger.py`와 운영 SQLite, PM `core.Ledger` 및 `slots.py`. PM 복원에서 기존 DB와 요청 JSONL 일치 검사와 실패 시 원자적 게시가 필요. |
| CPU/GPU 브로커·병렬 | 두 시스템 모두 개선 필요 | CM의 Kaggle 예약·동일 ID 회수와 PM `broker.py`의 CPU 관측·리스 및 원격 intent. 양쪽 실제 점유율에 기반한 공동 할당은 입증되지 않았다. |
| GitHub·Drive 백업·복원 | 구현됐지만 검증 부족 | CM seq40 두 Drive 복제본 및 파일별 읽기 검증. PM Git 스냅샷·Drive tar SHA-256·JSONL 복원. Git 백업의 브랜치 사전 검사, 사용자 변경 스테이징 방지, SQLite WAL 일관성 보강 필요. |
| 사전등록·권한 | 연구별로 독립 유지해야 함 | CM `continuous_contracts.py`와 고정 falsifier. PM 헌장·`AuthorityGate`·P18·Cycle 15 보류를 유지하고, Director의 식별 불가능 사유를 입력·시드 배정 전에 고정하는 경로 추가. |
| Reviewer 정보 격리 | 두 시스템 모두 개선 필요 | CM 독립 P6 재계산, PM 별도 소스·작업 디렉터리·결과 비교. PM의 Executor 전체 소스가 Codex Reviewer 프롬프트에 포함되어 인라인 수치·코멘트가 전달될 수 있다. 코드 읽기 제한과 OS 격리는 검증 범위가 다르다. |
| 체크포인트·중간 보존 | 구현됐지만 검증 부족 | CM 상태·실행 영수증. PM arm×seed 저장소, 단위 검증, CPU 완료 영수증 및 안전 정지. 전원 단절에서 완료 여부가 불명확한 단위는 검토 대상이다. |
| 오류 분류·재시도 | ContraMamba에 존재하지만 ProtoMind Codex 진입점에 일부 누락 | CM의 원본 terminal event 보존·확정 실패만 새 시도·reset 대기. PM의 완료/미확정 구분과 제한된 확정 실패 재시도를 재사용하고 초기화 계획을 연결. |
| 정지·재개 | 구현됐지만 검증 부족 | CM Windows 스케줄러·STOP. PM STOP_REQUEST·잠금·checkpoint. PM 새 작업 스케줄러 등록과 실제 재부팅은 별도 운영 검증 대상. |
| 실패에서 후속 결정 | ProtoMind에 이미 구현·검증됨 | CM seq36 기술 실패 후속과 독립 P6, PM Cycle 14 기각·반증과 P18 selection context 및 가설 지문. |
| Cycle 전환·Memory | 연구별로 독립 유지해야 함 | CM `continuous_memory.py`의 단조 계보, PM `ResearchMemoryManager`의 리비전·반증·계보와 기존 14개 완료. 원장, 시드, 저장소를 공유할 이유가 없다. |

과거 ProtoMind Codex 설치본의 `continuous.py`, `core.py`, `providers/sdk.mjs`는 `C:/pm-codex-orchestrator`와 80개 항목의 `PM_resume_local_latest_20261116T143609Z.zip`에서 확인했다. SDK SHA-256은 `e0f5c9a14a090c2872be95ada5bab050d92b2fa50934ac05f8dff54185525fd8`다. ContraMamba 설치본의 원본·수정 ZIP, `CONTINUOUS_RESUME_VERIFICATION_20261116.json`, `SEQ40_DRIVE_SYNC_VERIFICATION.json`로 이전 실행 근거를 확인했다. 과거 실험을 이번에 재실행하지 않았다.

이식 범위는 공급자 초기화 영수증과 정지 가능한 대기 정책이다. 기존 Python 할당량 분류기, CLI, 슬롯, Supervisor를 재사용했다. 복구·백업의 검증 순서, 네임스페이스 바인딩, Reviewer 입력과 식별 가능성 보류는 기존 ProtoMind 경로에서 보강했다. [통합 검증 보고서](CODEX_AUTOMATION_VALIDATION_KO.md) · [운영·복구 설명서](CODEX_AUTOMATION_RUNBOOK_KO.md)
