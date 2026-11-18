# Cycle 15 V2 백업과 재현

합성 진단 구현 커밋 `bda2a57b90f02bf753400018d0eedd4258151b86`을 연구 브랜치 `research/antigravity-autonomous`에 기록했다. 후속 증거 커밋에는 한국어 결과 보고, 합성 범위 잠금, 독립 Reviewer 소스, 비교 영수증과 후속 설계안을 보존한다. [GitHub 연구 브랜치](https://github.com/9terry-student/ProtoMind-Growth/tree/research/antigravity-autonomous)

Drive의 기존 `AntigravityContinuous/recovery_backups` 폴더에 신규 ZIP을 추가했다. 연결 도구에서 이름·파일 ID·부모 폴더·MIME·크기를 확인했다. 업로드 전 1,252,355바이트의 SHA-256과 Drive Desktop에서 다시 읽은 SHA-256은 `b528b0f9d064f6b2d2d9ca22c2854c5a1093ea9e59afa287a4ce7717a4ddbb6a`로 일치했다. 압축 내부의 콘텐츠 114개를 각각 다시 해시했다. 파일별 SHA-256과 크기는 `SHA256SUMS.json`과 동일한 Git 색인에 있다. 공식 SQLite는 읽기 전용으로 조회했고 아카이브에는 해시 체인이 검증된 합성 원장 JSONL만 포함했다. [Drive ZIP](https://drive.google.com/file/d/1rbK-qBzYNIrq5MU1YRmg0ZxkLuAXjZVN/view?usp=drivesdk) · [Drive 영수증](../research_snapshots/antigravity/c15_v2_validation/DRIVE_RECEIPT.json) · [파일별 SHA-256](../research_snapshots/antigravity/c15_v2_validation/ARTIFACT_INDEX.json)

## 재현과 복구

1. Drive에서 받은 ZIP의 SHA-256을 대조하고, 새 임시 디렉터리에 풀어 모든 파일의 크기와 SHA-256을 `SHA256SUMS.json`과 대조한다. `implementation/GIT_SOURCE.zip`을 별도 디렉터리에 풀거나, 같은 커밋의 Git 아카이브를 사용한다. 잠금 기록은 변경 파일의 Git 객체와 런타임 아카이브 해시를 모두 제공한다.
2. Python 3.13.2와 NumPy 2.5.3에서 소스 디렉터리를 작업 디렉터리로 삼아 실행한다. 새 출력 경로는 시스템 임시 디렉터리 바로 아래여야 한다. 예제의 경로가 존재하면 자동 재실행이 아니라 기존 영수증 점검이 수행된다.

   ```powershell
   $output = Join-Path ([System.IO.Path]::GetTempPath()) 'pm-c15-v2-reproduction-01'
   python -B -m pm_autonomous.c15_v2 $output
   python -B -m pytest pm_autonomous/tests/test_c15_v2.py -q
   ```

3. 백업에서 풀어 놓은 `reviewer` 경로에서 독립 예측과 지표를 새 경로로 출력하고, 해당 세 파일과 Reviewer 소스를 별도 비교 디렉터리에 둔다. `$reviewDirectory`는 `raw.json`, `reviewer_v2.py`, `reviewer_predictions.json`, `reviewer_metrics.json`이 들어 있는 비교 경로다. `$comparison`은 새 출력 JSON 파일 경로다.

   ```powershell
   python -B "$reviewDirectory/reviewer_v2.py" "$reviewDirectory/raw.json" "$reviewDirectory/reviewer_predictions.json" "$reviewDirectory/reviewer_metrics.json"
   python -B -m pm_autonomous.c15_compare $output $reviewDirectory $comparison
   ```

4. `executor/COMPLETE.json`으로 체크포인트와 계보 해시를 확인한다. 합성 원장은 `Ledger.restore_from_jsonl`로 새 임시 SQLite를 구축해 검증한다. 실패 영수증을 유지한다. 완료·실패 영수증 둘 다 없는 경로는 `UNKNOWN_OUTCOME` 상태이며 진행 증거를 확인하기 전 같은 작업을 반복하지 않는다. 공식 V1 및 기존 슬롯의 복구·운영은 기존 규약을 따른다. [공식 운영·복구 규약](CODEX_AUTOMATION_RUNBOOK_KO.md)

별도 임시 SQLite에서 실제 복구를 실행했고 합성 원장 7개 이벤트와 잠금 기록의 head가 일치했다. Git 게시 뒤 공식 SQLite 116개 이벤트와 head, ResearchMemory Revision 20, V1 보류, 슬롯 INTENT의 원래 해시를 다시 확인했다.

## 헌장 준수 검토

| 원칙 | 적용 및 검증 범위 |
| --- | --- |
| P01–P07 | 관측 수치만을 입력으로 사용한다. 알려진 세계 해답은 평가기에 두고 초기 표현족, 라우팅, 읽기층과 학습 데이터의 편향 범위를 명세한다. |
| P08–P09 | 고정 행동 로그에서의 조건부 수정과 동결 표현의 실제 전이·제거·셔플을 검사한다. 자기 경험 선택은 이 진단 범위 밖이다. |
| P10–P12 | 획득·동결·수정 체크포인트를 보존한다. 유효성 결함과 성능 문턱을 각각 평가하고 좁은 합성 과제를 아키텍처의 일반적 우월성으로 확대하지 않는다. |
| P13–P16 | CPU 합성 실행, 독립 소스와 출처, 가설과 반례를 해시로 연결한다. 헌장과 공식 연구 기록을 보존한 채 별도 후속 제안을 남겼다. |
| P17 | 변수·표현·체크포인트 및 의존 재검증 결정을 관측하고, 별도 질의의 합성 오차를 함께 기록한다. |
| P18 | B 설명 체계와 예측 생성, D 증거에 따른 이론 수정, E 지식의 재사용과 전이의 제한된 기제 진단이다. A 자율적인 개념·가설 생성, C 경쟁 가설 구별, F 형식적 지식 발견은 후속 설계에서 따로 검증할 축이다. |

P18 평가축 이름은 헌장의 정의를 사용한다. 보존된 실행 명세와 결과에 적힌 목표 설정·능동 실험·형식 추론은 후속 활동의 예시다. [연구 헌장](RESEARCH_CONSTITUTION.md)
