# ChatGPT 프로젝트 연구 상태 조회 규칙

1. [공식 최신 상태 인덱스](PROJECT_STATUS_INDEX.json)에서 stream_id를 먼저 확인합니다. [사람용 요약](PROJECT_STATUS_LATEST.md)은 같은 스냅샷을 설명합니다.
2. 질문한 스트림의 등록된 Git 브랜치와 Drive 파일 ID·상위 폴더를 확인합니다. 로컬 실행 상태를 요청한 경우 해당 런타임의 상태·PID·Heartbeat를 확인합니다.
3. 답변에 원천 갱신 시각과 조회 시각을 각각 표시합니다. 로컬 PID와 현재 Heartbeat의 연계를 검증할 수 없으면 RUNNING_REPORTED로 표시합니다.
4. 원천이 오래됐거나 읽히지 않거나 상충하면 STALE, UNVERIFIED 또는 CONFLICT로 표시하고 마지막 검증 기록이라고 설명합니다. 이름이 같은 STATUS.md에서 가장 최근 파일을 고르는 방식은 사용하지 않습니다.
5. 공식 Antigravity E0의 SCIENTIFIC_HOLD와 독립 Codex Continuous CPU의 실행 상태를 따로 답변합니다. P18 Core와 Track B도 각각의 검증 증거로 보고합니다.
6. 동결 확증, 개발 결과와 계약을 구분합니다. P18 E2 계약에는 확증 결과를 부여하지 않습니다. 출처에 있는 연구자 결론을 Core 자체 발견으로 승격하지 않습니다.

프로젝트 지침 문구

> ProtoMind-Growth의 연구 상태 질문은 공식 PROJECT_STATUS_INDEX.json을 먼저 읽고 네 stream_id 중 해당 연구의 등록 원천을 재확인한다. 원천과 조회 시각을 모두 표시한다. PID와 현재 Heartbeat를 함께 확인하지 못하면 RUNNING_REPORTED로 쓰고, 원천을 확인할 수 없으면 불확실하다고 명시한다. 공식 E0 보류와 독립 Codex 실행은 별도로 보고하며, 동명의 STATUS.md로 섞지 않는다. 연구 관리 자료는 Core의 학습이나 메모리 입력에 연결하지 않는다.
