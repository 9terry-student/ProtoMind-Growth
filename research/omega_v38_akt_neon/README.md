# ProtoMind-OMEGA v3.8 AKT

H-OMEGA-AKT-001은 자율적 지식 전이를 검증한 CPU 전용 DEV 연구다. 검증 대상은 세 가지다. 첫째, 학습 가치에 기반한 부모 검색. 둘째, 같은 창에서 측정한 올바른 부모의 인과적 가치. 셋째, 자연 생애의 연속·재귀·누적 학습. [결과](RESULTS_KO.md) · [수학](MATH_KO.md) · [v3.7 독립 감사](AUDIT_V37_KO.md) · [연구 원장](RESEARCH_LEDGER_KO.md)

기준은 v3.7 MDI 연구 10c454d, 통합 427265c, 릴리스 목표 5d756a3이다. v3.7 소스(`research/omega_v37_mdi_neon/src`)는 수정 없이 import한다.

## 핵심 결과

- 올바른 부모는 같은 창·같은 학습기에서 부모 없음보다 +.0059, 무관 부모보다 +.0127, 정답과 무관한 무작위 부모보다 +.0137 낫다. **개발 지지.**
- 자율 검색은 오라클 이득의 21.5%만 회수한다. 관련 부모가 없는 문제에서는 +.0063을 해친다. **개발 반증.** 원인은 희소 행동 방향에서 부모가 타당한지 수동 자료로 식별할 수 없다는 점이다.
- 학습 가치 선택(Probe)은 decoy에서 예측 가치 선택보다 +.0008 낫다. 등록 문턱 .003에 미달이다. **개발 반증.**
- 자연 생애의 연속 전이, 재귀 획득, 누적 성장은 모두 문턱 미달이다. 표현 전이와 질문은 관문이 닫혀 미실행이다.
- v3.7 개정 이득 +.0252 가운데 +.0248은 실제 변화 시점(경계 지식)에서 나왔다. **교란.**

## 동결 계약과 결과

- [루트 DEV 계약](OMEGA_V38_AKT_DEV_CONTRACT.json) · [배터리 계약](contracts/BATTERY_CONTRACT.json) · [생애 계약](contracts/LIFE_CONTRACT.json) · 동결 영수증 [배터리](contracts/FREEZE_battery.sha256), [생애](contracts/FREEZE_life.sha256)
- 보고서: [v3.7 감사](reports/audit_v37.json), 배터리 [재현](reports/battery_aktBatRep001.json)과 [탐색](reports/battery_aktBatExp001.json), 생애 [재현](reports/life_aktLifeRep001.json)과 [탐색](reports/life_aktLifeExp001.json), [기계 검증](reports/verification.json)

## root

| 용도 | 구간 |
|---|---|
| 보정 | 114001–114008 |
| 탐색 | 114101–114116 |
| 재현(주 판정) | 114201–114248 |
| v3.7 감사(이미 사용된 DEV, 감사 전용) | 113401–113440 |
| 확증 예약(미실행) | 114901–114948 |

봉인 집합과 기존 확증 전용 환경은 사용하지 않았다.

## 실행

저장소 루트에서 Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, 단일 BLAS 스레드로 실행한다. 실행 ID가 이미 있으면 종료한다. 분석기와 검증기도 기존 보고서를 덮어쓰지 않는다. 재실행할 때는 새 ID를 쓰거나 기존 파일을 다른 곳에 보존한다.

```text
python research/omega_v38_akt_neon/src/audit_akt.py
python research/omega_v38_akt_neon/src/battery_akt.py replication aktBatReplay001
python research/omega_v38_akt_neon/src/analyze_battery.py aktBatReplay001
python research/omega_v38_akt_neon/src/life_akt.py replication aktLifeReplay001
python research/omega_v38_akt_neon/src/analyze_life.py aktLifeReplay001
python research/omega_v38_akt_neon/src/verify_akt.py
```

첫 인자는 `calibration`, `exploration`, `replication` 가운데 하나다. root는 루트 계약에서 읽으며, 새 root는 받지 않는다. CPU 시간 필드를 제외한 출력은 결정적이다. 검증기는 같은 root를 다시 실행해 CPU 필드를 뺀 출력이 같은지 확인한다.

## 원시 자료

`runs/`는 git에 넣지 않는다. 보존 폴더의 `omega_v38_akt_neon_runs.zip`에 `runs/<ID>` 상대 경로 그대로 들어 있다. 각 root의 JSON에는 문제별·예산별 팔 결과, 선택, 경보와 진단이 있다. 생애 JSON에는 맥락별 정지·패널·CPU·선택 계보가 있다. NPZ 체크포인트에는 숫자 배열만 있어 Python 객체 로드가 필요 없다. 해시는 `SHA256_MANIFEST.json`에 있다. 보존 위치는 Drive `ProtoMind-Archive/omega_v38_akt_neon`이다. v3.7 기준 자료는 [v3.7 Drive 폴더](https://drive.google.com/drive/folders/1ykvD_zBUI_GOFalA1PF0J9yexlJgl7kk)에 있다.
