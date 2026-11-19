# Cycle 15 V2 합성 실행과 독립 검증 보고서

2026-11-20 KST. 상태는 **`LOCK_PENDING`**이다. Windows에서 합성 5세계의 실행, 체크포인트 재로딩, 독립 수치 대조와 중단 후 재개를 확인했다. 두 번의 독립 설계 검토는 정식 잠금을 보류했다. V1 HOLD와 슬롯, 부모 사전등록을 보존했다. 공식 V2 세계 배정과 공식 작업 발행은 0건이다. [실행 계약](CYCLE15_V2_CANDIDATE_KO.md) · [수치 명세](../pm_autonomous/c15_spec.json)

## 식별 가능한 비교와 판정

V1에서는 R1–R3 관측이 같은 두 세계에서 서로 다른 R4 계수가 가능하다. V2의 24개 관측 지원은 완전 랭크의 이차 읽기층을 식별할 수 있게 한다. 학습 표현이 지원과 질의 전체에서 참 특징의 비퇴화 아핀 변환일 때 무정규화 이차 함수공간이 일치한다. 실제 ridge에는 축소 편향이 있다. 참 설계 적격성과 학습 표현 붕괴를 따로 기록하고, 11 또는 01이 붕괴하면 낮은 대조군 점수로 운영 판정을 통과할 수 없게 했다.

Track 1의 두 요인은 Phase 1 학습 가중치의 재사용과 Phase 2 기울기 공유다. Track 2의 두 요인은 공통 검출기 아래에서 일반 행 일부를 과거 반례로 교체하는 재생 정책과 학습 그래프로 표적을 우선하는 선택 정책이다. B 재검증은 행동 경로이고 독립 체크포인트에서의 합성 B 점수는 예측 성능이다. 별도의 직접 B는 관측 부모를 입력하는 진단이다. 아래 수치는 외부에서 정한 선형 표현족과 제한 DAG에서의 유한 합성 벤치마크 결과다. [세계별 점수·짝차](../evidence/c15_v2_candidate/METRICS.json)

| 운영 지표 | 합성 묶음 |
| --- | ---: |
| Track 1 11의 R4 R² | 0.9947 |
| 통합 고정 시 재사용 이득 | +0.1982 |
| 재사용 허용 시 통합 효과 | +0.0021 |
| Track 2 S=1의 M 효과, 사후 A/B 평균 R² | +0.6157 |
| Track 2 M=1의 S 효과, B 재검증 recall | +0.60 |
| Track 2 A/B 평균 R² 상호작용 | +0.3604 |
| 11의 사후 A 및 합성 B R² | 0.4160 / 0.2701 |
| 11의 합성 B 사후 변화 | −0.6166 |
| 11의 C 파라미터 보존율 및 사후 R² | 1.00 / 0.99997 |

Track 1은 두 운영 문턱을 충족했다. Track 2는 A·B 사후 R²와 B 사전 대비 개선 문턱을 놓쳐 합성 운영 주장을 기각했다. 코드 보강은 자료 생성, 성능 문턱과 기존 숫자 예측을 보존했다. 두 참고 정책의 V1 재현 범위는 실행 계약의 차이 보고에 적었다.

## 독립 검토와 실행 증거

- 최초 독립 Codex 세션 `01a1f5a6-85d3-7963-8b3e-f22eb4c8c3cf`와 재검토 세션 `01a1f5ae-5ec3-7571-8eff-15e4d6f85e27`은 부모 사전등록, 설계 문서 및 파라미터 명세로 검토했다. Executor 코드와 결과를 전달하지 않았다. 두 세션 모두 `LOCK_PENDING`을 반환했다. 포함 사용량과 구매 크레딧 0의 영수증을 보존했다. [최초 검토](../evidence/c15_v2_candidate/REVIEW_INITIAL.md) · [재검토](../evidence/c15_v2_candidate/REVIEW_FOLLOWUP.md)
- 이전 독립 구현을 별도 디렉터리에서 수치 관측 파일로 다시 실행했다. 숫자 38,083개와 기타 값 190개의 위반은 0건이었다. 최대 절대 차이는 7.1054×10⁻¹⁵이었다. 최초·재검토 세션의 설계 판정과 과거 Reviewer의 독립 코드 재실행은 각각 별도의 증거다. [수치 대조](../evidence/c15_v2_candidate/INDEPENDENT_NUMERICAL_COMPARISON.json)
- 두 세계에서 중단한 실행을 재개했고 별도의 처음부터 실행과 126개 결정적 파일의 SHA-256이 일치했다. 새 프로세스의 체크포인트 해시 검사, 오라클 필드 거부, S=0 선택 입력 절단, M=0의 과거 기록 배제, 완료 영수증의 파일 누락, 실프로세스 강제 종료 후 `UNKNOWN_OUTCOME`을 검사했다. 합성 원장 7개 이벤트를 임시 SQLite에 복구했다. [재현 증거](../evidence/c15_v2_candidate/REPRODUCTION.json) · [테스트 영수증](../evidence/c15_v2_candidate/TEST_SUMMARY.json)
- Windows 11 / Ryzen 9 5900HX / Python 3.13.2 / NumPy 2.5.3에서 55팔을 포함한 100개 워커를 순차 실행했다. Git 소스를 압축에서 풀어 종료까지 측정한 부모와 모든 워커의 CPU 합계는 최초 6.671875초, 중단·재개 합계 7.21875초였다. 두 값 모두 160초 상한 이내였다. Windows Python 할당량은 tracemalloc이며 전체 RSS는 계측하지 않았다. 작업 트리의 기존 실행 문서가 CRLF이고 Git 아카이브는 LF여서 INTENT 문서 해시가 달랐다. 최종 증거는 Git 아카이브에서 생성했으며 과학 산출물의 해시는 일치했다. [환경·의존성](../evidence/c15_v2_candidate/SOURCE_AND_DEPENDENCIES.json)
- 후보 테스트는 작업 트리와 복구 소스에서 각각 11개 통과했다. 기존 자동화는 195개 통과, Linux 전용 2개 건너뜀이었다. 구버전 Track B의 첫 시도에서는 역사 체크포인트 누락으로 96개가 실패했다. 별도 임시 소스에 릴리스 매니페스트와 해시가 같은 체크포인트만 복원하고 v0.6의 Linux 경로를 테스트 안에서 매핑했다. 구버전 최종 합계는 184개 통과, CUDA 전용 7개 건너뜀이었다. [실행별 테스트 영수증](../evidence/c15_v2_candidate/TEST_SUMMARY.json)

## 공식 기록 대조와 잠금 조건

요청 기준 `70225c9`에서 실제 시작 `a6b0e39`까지 66개의 선행 커밋이 있었다. 처음 116개 공식 이벤트는 기준 JSONL과 바이트 단위로 대조했고 기존 14개 완료 기록과 ResearchMemory Revision 0–20의 해시를 확인했다. 이미 진행된 라이브 원장 152개·17개 완료·Revision 23은 이번 작업 전후 값이 같았다. Cycle 14의 반증 분류, V1 HOLD, V1 슬롯의 단일 `INTENT`, V2 부모 사전등록도 일치했다. [읽기 전용 대조](../evidence/c15_v2_candidate/OFFICIAL_BOUNDARY.json)

다음 조건은 정식 세계 배정 전에 해결해야 한다.

1. 제한된 R4 OOD 축·부호 적용 범위와 V1 retirement/purge 포팅, 사전 레짐 정상 범위 질의를 독립 검토 후 확정한다.
2. 반례 기록 부족의 생성 적격성 판정, 계측·외부 증거 미결과 불변성 위반의 우선순위를 고정한다.
3. 체크포인트·정보 격리와 미터링의 정식 신뢰 범위를 검증하고 잠근다. 별도 권한에 의한 OS 격리는 이번에 검증하지 않았다.
4. 독립 수탁자가 개발·잠금 확인·독립 재현 각 5세계의 중복 검사, 봉인, 접근 제어와 공개 순서를 검증한다. 사용자가 승인한 후속 전이는 기존 V1 HOLD와 슬롯을 보존해야 한다.

정식 잠금 이후에도 잠금 확인과 독립 재현이 각각 유효하게 완료되고 모든 주 문턱을 충족해야 후보 효과를 지지할 수 있다. [잠금 상태와 명세 해시](../evidence/c15_v2_candidate/LOCK_STATUS.json)

## 복구

Drive에서 받은 ZIP 전체의 SHA-256을 게시 영수증과 대조한다. 압축을 풀기 전에 ZIP의 `SHA256SUMS.json`으로 모든 멤버를 확인한다. `implementation/GIT_SOURCE.zip`을 새 작업 디렉터리에 풀고 지정된 Python·NumPy 버전을 사용한다. 기존 결과를 보존하고 새 시스템 임시 디렉터리 자식 경로를 사용한다.

```powershell
$output = Join-Path ([IO.Path]::GetTempPath()) 'pm-c15-v2-recovered-check'
python -B -m pm_autonomous.c15_v2 $output
python -B -m pytest pm_autonomous/tests/test_c15_v2.py -q
```

`predictions.json`과 `metrics.json`의 해시를 `REPRODUCTION.json`과 비교한다. 독립 수치 비교는 아카이브의 `independent-numerical-review`에서 Reviewer 소스에 그곳의 `raw.json`만 제공한 뒤 `python -B -m pm_autonomous.c15_compare <output> <review-dir> <comparison.json>`으로 수행한다. 합성 원장 JSONL은 새 SQLite 경로에 `Ledger.restore_from_jsonl`을 사용해 복구한다.
