# v0.7 복구 조사 및 재구현 출처

조사일: 2026-11-11 (Asia/Seoul).

사용자 설명에 따르면 기존 작업은 사용자가 취소한 것이 아니라 Antigravity의 `Individual quota reached` 오류로 중단됐다. 원래 경로는 `/home/antigravity/9terry-student/ProtoMind-Growth`, 미게시 브랜치는 `research/v07-active-relation-probing`이다.

## 확인한 사실

- 현재 Windows 프로젝트 미러와 접근 가능한 로컬 디스크에서 연구용 `track_b_v07/controller.py`를 찾지 못했다. v0.7 미커밋 파일의 내용·수정 시각·Git 상태는 확인할 수 없었다.
- GitHub `9terry-student/ProtoMind-Growth`의 원격 heads는 main `e2e04a4` 및 v0.6 `dd717f7300c93b4c992c3935420a2c1ca6a95e97`이었다. v0.7 원격 브랜치는 없었다.
- 연결된 Google Drive 연구 폴더 `1h26OEu_xXRcRhk0FsQLwY2xrhwGu8PQ6` 목록에 v0.6 소스·결과 ZIP 및 보고서는 있지만 v0.7 산출물은 없었다.
- 기준선을 새 로컬 폴더 `v07_recovery`에 clone했다. 최초 작업 트리는 clean이었다. `preservation/v06-dd717f7` 로컬 참조도 만들었다.
- 공식 문서의 원격 CLI 절차를 사용해 프로젝트 `9terry-student/ProtoMind-Growth`를 찾았으나 `/resume`은 `No conversations available`을 반환했다. 로컬 기록에 남은 기존 대화 `0f70c761-1d27-486c-8624-c1d8dd4ac627` 직접 열기는 `Conversation Not Found`로 종료됐다. 이 ID가 v0.7 대화라는 증거는 없으며, v0.6 산출물 기록에서 발견한 ID다.
- 원격 작업에 새 연구 프롬프트·파일 변경·reset·checkout·삭제 명령을 보내지 않았다. CLI 연결만 종료했다.

## 복구 가능성 판정

**현재 제공된 접근 경로로 원본 v0.7을 회수하지 못했다. 영구 소실을 확인한 것은 아니다.** 공식 문서는 웹·앱·CLI에서 기존 원격 대화를 재개하는 방법을 제공하지만, 조회한 문서에서 임의 SSH 접속 또는 직접 원격 파일시스템을 마운트하는 복구 경로는 찾지 못했다. 원래 웹 대화에서 파일 다운로드가 가능해지거나 제공자가 접근을 복원하면 향후 회수 가능성이 남는다. 사용량 한도 해제가 파일 접근을 복원하는지 또한 확인하지 못했다.

출처: [Google Antigravity Remote Agents](https://antigravity.google/docs/remote-agents), 특히 Resume remote conversations 및 Features not available in remote agent sessions. 문서에 따르면 원격 CLI에서는 직접 `!` 터미널 명령 실행이 지원되지 않는다. 따라서 로컬 shell을 원격 shell로 간주하지 않았다.

사용자의 후속 허가에 따라 **별도 로컬 브랜치에서 v0.6 기준선으로 재구현**한다. 이는 Antigravity 미커밋 구현을 복구·검토했다는 뜻이 아니다. 원본 원격 폴더는 접촉하지 않으며, 향후 확보되면 별도 비교해야 한다. Git push 시에도 원격 브랜치가 여전히 없는지 재확인하고, 이미 생겼다면 덮어쓰지 않는다.

## 재구현 경계

- `track_b_v07/loop.py`는 v0.6 loop의 명시적 파생본이다. A/B/C/D 수치 동등성을 테스트한다.
- `track_b_v07/controller.py`는 기존 제어기를 확장하고 별도의 수치 기반 능동 탐색 정책을 제공한다.
- 기존 `track_b_origin`, `track_b_v02..v06`, 기존 결과와 모델은 수정하지 않는다.
- v0.5 공식 3개 checkpoint ZIP은 Drive에서 별도 `evidence/`에 복원하고 해시로 고정한다. 기존 모델은 재훈련하지 않는다.
- v0.6 최종 확인 시드에서 실험을 실행하지 않는다. 코드 검토와 과거 보고서 열람은 실험 재사용과 구분한다.
