# ProtoMind-Growth 연구 상태와 교차 증거

[공식 최신 상태](PROJECT_STATUS_LATEST.md) · [상태 인덱스](PROJECT_STATUS_INDEX.json) · [원천 등록표](PROJECT_RESEARCH_SOURCE_REGISTRY.json) · [ChatGPT 조회 규칙](CHATGPT_RESEARCH_STATUS_QUERY_RULES.md)

[교차 분석](CROSS_TRACK_RESEARCH_SYNTHESIS.md) · [근거 원장](CROSS_TRACK_EVIDENCE_LEDGER.jsonl) · [열린 문제](CROSS_TRACK_OPEN_PROBLEMS.md) · [통합 실험 제안](INTEGRATION_EXPERIMENT_PROPOSALS.md) · [스냅샷 해시](PROJECT_STATUS_SHA256.json)

## 실행

Python 3.13과 Git을 사용하는 연구 관리 수집기입니다. Codex 또는 Antigravity 모델 호출, 새 연구 실험, 시드 발급이 없습니다. 운영 연구 작업트리와 공식 원장은 읽기 전용이고 이 브랜치와 Drive의 ProtoMind-Research/ProjectResearchStatus에만 게시합니다.

- 읽기 전용 통합 확인은 python -B run.py 명령입니다. 결과는 이 작업트리의 .local/snapshots 에 저장됩니다.
- Windows 작업은 install_windows.ps1이 등록합니다. 기존 연구 예약 작업의 정의는 별도입니다. 새 작업은 15분 간격과 해당 사용자의 로그온 시 실행하며, 사용자 로그온 후 연결되는 Drive Desktop을 사용합니다.
- 수집은 Git 원격 HEAD에 고정합니다. 출처 증거가 맞는 후속 버전은 자동 선택하며, 새 스키마는 미검증 후보로 표시하고 이전 확증을 보존합니다. P18 및 Track B의 검증은 게시한 동결과 독립 검증 기록의 무결성 확인입니다.
- 로컬 파일은 스냅샷 포인터를 원자적으로 교체합니다. Git은 단일 작성자 잠금과 fast-forward 게시 후 해시를 대조합니다. Drive Desktop 경로에서 바이트와 파일 시각을 다시 읽습니다. Desktop 캐시와 별개인 클라우드 확인은 연결된 Drive 파일의 ID 및 갱신 시각을 조회합니다.
- 변경 없는 관측은 기존 스냅샷과 커밋을 사용합니다. 최근 수집 시도와 실패 이유는 .local/LAST_POLL.json에 기록합니다. Drive 게시 검증에는 PROJECT_STATUS_SHA256.json 매니페스트를 사용합니다.

원시 증거를 실행하거나 연구 사이에 전달하지 않습니다. 교차 원장은 허용된 출처 링크, 집계 수치와 판정만 보관합니다. 시드, 정답, 규칙, 학습된 기억은 연구 관리 출력에 포함하지 않습니다.
