# ProtoMind-OMEGA v3.9 EDI

H-OMEGA-EDI-001은 CPU 전용 DEV 연구다. 질문은 세 가지다. Core가 평가자 정보 없이 자신의 지식 결손을 찾을 수 있는가? 그 결손을 메울 경험을 실제 행동으로 얻을 수 있는가? 그 경험이 기존 지식의 검증과 재사용, 정지 판단, 연속 생애에서 쓸모가 있는가? [결과](RESULTS_KO.md) · [수학](MATH_KO.md) · [v3.8 추가 감사](AUDIT_V38_KO.md) · [연구 원장](RESEARCH_LEDGER_KO.md)

기준은 v3.8 AKT(GitHub 미게시)다. v3.7 427265c/5d756a3 위에 v3.8 패치를 적용한 상태를 쓴다. v3.8·v3.7 소스는 수정 없이 import한다.

## 핵심 결과

- 평가 격자 없이 Core가 고른 4개 질문이 decoy에서 수동 Probe20보다 +.0060 낫고, 여섯 문제 전체도 개선된다(ActiveIdentifiability 지지).
- 자율 경계 회수율은 .779, 무관 문제 해는 .0008이다(AutonomousRetrieval 지지). 같은 능동 경험에 조건화하면 회수율은 .472다.
- 같은 능동 전사에서 부모의 추가 가치는 +.0019로 문턱 .002에 미달했다(KnowledgeSpecificValue 반증). 지식을 이용한 질문 선택은 단순 정보량 기준과 같았다(QuestionUtility 반증). 질문 개시는 불필요한 문제를 구별하지 못했다(AdaptiveInquiry 반증).
- 실제 종료 정지의 목표 충족률은 .55에서 .98로 올랐다. 원인은 획득 정책이며, 새 정지 조건의 효과는 0이었다. 연속 생애에서 능동 질문과 예측분산 정규화 탐지기는 자율 경계와 양립했다(+.0033, 거짓 경보 −3.1).

## 계약과 보고서

- [루트 계약](OMEGA_V39_EDI_DEV_CONTRACT.json) · [배터리](contracts/BATTERY_CONTRACT.json) · [정지](contracts/STOP_CONTRACT.json) · [생애](contracts/LIFE_CONTRACT.json) · 동결 영수증 `contracts/FREEZE_*.sha256`
- 보고서: `reports/battery_ediBat{Rep,Exp}001.json`, `reports/stop_ediStop{Rep,Exp}001.json`, `reports/life_ediLife{Rep,Exp}001.json`, `reports/verification.json`

## root

| 용도 | 구간 |
|---|---|
| 보정 | 115001–115008 |
| 탐색 | 115101–115116 |
| 재현(주 판정) | 115201–115248 |
| 확증 예약(미실행) | 115901–115948 |

## 실행

저장소 루트에서 Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, 단일 BLAS 스레드로 실행한다. 실행 ID가 이미 있으면 종료하며, 분석기는 기존 보고서를 덮어쓰지 않는다.

```text
python research/omega_v39_edi_neon/src/battery_edi.py replication ediBatReplay001
python research/omega_v39_edi_neon/src/analyze_battery_edi.py ediBatReplay001
python research/omega_v39_edi_neon/src/stop_edi.py replication ediStopReplay001
python research/omega_v39_edi_neon/src/analyze_stop_edi.py ediStopReplay001
python research/omega_v39_edi_neon/src/life_edi.py replication ediLifeReplay001
python research/omega_v39_edi_neon/src/analyze_life_edi.py ediLifeReplay001
python research/omega_v39_edi_neon/src/verify_edi.py
```

## 원시 자료

`runs/`는 git에 넣지 않는다. 보존 폴더의 `omega_v39_edi_neon_runs.zip`에 있다. 배터리 NPZ에는 평가자 배열(법칙, 은행 적합)과 운영 전사(행동, 센서, 결과, 질문 여부)가 들어 있다. 정지 NPZ에는 정지 시점 운영 상태만 들어 있다. 생애 NPZ에는 평가자 법칙만 들어 있다. 해시는 `SHA256_MANIFEST.json`에 있다. 보존 위치는 Drive `ProtoMind-Archive/omega_v39_edi_neon`이다.
