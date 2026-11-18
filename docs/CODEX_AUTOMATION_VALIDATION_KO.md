# ProtoMind Codex 자동화 통합 검증

2026-11-19 KST. Windows 11 Pro, Python 3.13.2, PyTorch 2.12.1+cpu, Git 2.54.0.windows.1, Codex CLI 0.169.0-alpha.11.1에서 확인했다. 변경 전 연구 브랜치 HEAD는 로컬 및 원격 모두 `1269033e01443f112b1ff329ef614ebf5aeb06d6`였다.

| 검증 | 결과 |
| --- | --- |
| 자동화 단위·회귀 | 기준선 65개 통과, 통합 이후 73개 통과. Linux 전용 fcntl 및 /proc 검사 2개를 Windows에서 건너뛰었다. |
| 역할·중복·원장 | 동일 세션/응답 재제출, 다른 세션 거부, 원장 커밋 직후 캡슐 복구, 요청·응답 해시, 기존 DB와 다른 JSONL의 복원 거부를 확인했다. |
| 완료·실패·불명확 재개 | 완료 CLI 이벤트, 확정 할당량 실패, 검증된 reset 시각, 미확정 이벤트와 중복 전송 차단을 확인했다. 대기 영수증에 묶인 슬롯은 reset 이전에 공급자를 재조회하지 않았다. |
| CPU 중단 | 단위 시험에서 완료 영수증이 있으면 재실행 없이 복구했다. 격리된 실제 Windows CPU 자식 실행 중 컨트롤러와 해당 자식을 강제 종료한 시험은 같은 INTENT 해시를 유지하고 `UNKNOWN_OUTCOME`으로 정지했다. 결과 파일 0개와 두 번째 실행 미발생을 확인했다. |
| Reviewer·정보 흐름 | Codex Reviewer에 전달된 패킷에서 Executor 코드와 수치 출력을 제외했다. 기존 파이썬 검사, 실행 경로 제한, 별도 작업 디렉터리, P18 출처·정보 흐름 시험을 적용했다. 네이티브 라이브러리까지 격리하는 OS 실행 경계는 검증 범위 밖이다. |
| Git·Drive·SQLite | 격리 bare Git에 스냅샷 전용 커밋을 push하고 원격 HEAD를 확인했다. 스테이징된 사용자 변경 보존, SQLite WAL에만 있던 이벤트의 백업, Drive 요청이 중단된 뒤 다운로드 SHA-256이 일치하는 파일의 재전송 없는 회수 시험을 통과했다. 기존 Drive Desktop 사이클 번들 16개를 모든 멤버 해시와 대조했다. |
| 과학적 보류 | 기존 및 구형 아카이브의 V1 보류를 확인했다. 새 합성 Director가 대조군으로 인과 효과를 구분할 수 없다고 선언하면 입력·시드·Executor 슬롯 단계 전에 보류된다. |

## 실제 Codex 합성 사이클

별도 상위 디렉터리의 연구 원장, 슬롯, 브로커 및 작업 공간에서 `ag-4c25450c2ee44073`을 실행했다. Director, Executor, Reviewer, Critic 각각 별개의 실제 세션이 확인됐다. Executor와 Reviewer의 정수 결과 `41` 및 결과 파일 SHA-256 `cb3482c0ef40514b4ac354cf0eb47a489cea7c67a0798746b3e650c846af4165`가 일치했다. Reviewer는 `VERIFIED_DIAGNOSTIC`을 반환했고 Critic은 합성 범위에서 판정했다. 합성 원장은 완료 1회 및 ResearchMemory Revision 1이다.

사용자가 같은 계정의 자동 충전 꺼짐을 확인했다. 네 호출 각각에서 공급자 조회가 포함 사용량과 구매 크레딧 잔액 0을 관측했다. 짧은 창의 호출 전 사용률은 57–59%, 긴 창은 9%였다. 최초 격리 준비에서는 Supervisor가 원장을 만들기 전에 오케스트레이터를 실행해 초기화 검사에서 멈췄다. 이후 실제 사이클에서 CPU 자원이 부족했을 때 `WAIT_RESOURCE`로 멈췄다. 자원이 회복된 뒤 같은 원장으로 재개하여 앞선 세 역할의 캡슐을 재사용했고 Critic만 새 호출했다. CPU 강제 종료 검증은 최초 프로세스 조회 경쟁 조건을 보완한 별도 루트에서 통과했다.

코드 진입점, 합성 장애·회귀, 실제 외부 Codex 연동까지 확인했다. 장시간 무인 운전, Windows 전체 재부팅, Linux 런타임, 원격 GPU 실제 제출, 프로젝트 간 실측 30:70 강제 배분, 실제 Drive 전송 회선 단절과 네이티브 라이브러리의 OS 격리는 확인하지 않았다. 초기화 대기는 가상 시각으로 시험했다.

## 보존 상태

- 공식 원장 SQLite, Git 연구 스냅샷과 Drive Desktop의 JSONL에서 116개 이벤트가 같았다. 원장 head는 `afbad0a6418d3d3393bb4a132788c380d63707c3ebdf6b6534ccc7ec5593cded`다. 완료 Cycle은 14개다.
- ResearchMemory 0–20 계보를 검증했다. 각 리비전은 Drive 바이트와 일치했고 Git은 JSON 내용이 일치했다. Cycle 14 V1의 무결성 기각과 V2의 `FALSIFIED_VERIFIED_BY_INDEPENDENT_REVIEWER` 기록을 확인했다.
- Cycle 15 V1 `ag-b08b25c1adb745ff`의 `SCIENTIFIC_HOLD`, `PROPOSAL.json`, `INPUT.json`, 슬롯 `4642f3806b6a4a1582fe0aa6f85f64ef`의 원본 INTENT를 확인했다. 등록된 개발 시드 5개는 이전 및 동결 확인 시드와 교집합이 0개다. 공식 슬롯 이벤트는 INTENT 1개, Executor 제출·공식 시드 실행은 각각 0회다.
- V2의 Drive 원본 13,957바이트를 재다운로드해 SHA-256 `c107c2cd5f99b9ea87384abd576fdf2e64a758875f00873cacdc8b36f9cf9be7`를 확인했다. `DESIGN_REGISTERED_PENDING_IMPLEMENTATION_LOCK`, 실행 승인 없음, 신규 시드 미배정 상태다. [Cycle 15 V2 사전등록](https://drive.google.com/file/d/13HeYzxOFctM6ILbHFcj_5gI2jD71oRpE/view)
- 공식 ProtoMind 연구 파일 3,589개, ContraMamba 설치 및 실행 상태 파일 4,534개, CLI 오케스트레이터 파일 1,085개, 연구 소스 파일 272개, 과거 ProtoMind 실행기 핵심 3개를 전후 SHA-256으로 대조했다. 임시 SQLite WAL·SHM과 설치 캐시를 파일 비교에서 제외했다. 공식 ProtoMind SQLite 이벤트는 별도로 조회해 JSONL과 대조했다.

파일별 SHA-256, Git 커밋, 실패·재개 로그, 계보 검증 스크립트와 합성 영수증은 배포 복구 매니페스트에 기록한다.
