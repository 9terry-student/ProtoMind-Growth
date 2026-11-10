# ProtoMind Track B v0.6 — Online Relation Validation and Adaptive Planning

## 개요

`track_b_v06`는 기존 Track B Origin v0.5 기능적 관계 그래프와 예측·계획 모듈 위에 **연속 경험 수집, 에피소드 분리 온라인 관계 재검증, 적응형 그래프 마스킹·복구 제어, 다단계 계획 실행 루프**를 통합한 패키지다.

## 모듈 구성

- `monitor.py` (`OnlineRelationMonitor`, `RelationRecord`): 관계별 상태(`CANDIDATE`, `ACTIVE`, `SUSPENDED`, `PENDING_REVALIDATION`), 근거 경험 ID(`fit_ids`, `selection_ids`, `confirmation_ids`), 예측 이득, 불확실성, 상태 전이 이력을 관리하며 원본 v0.5 간선 가중치를 불변으로 보존한다.
- `controller.py` (`AdaptiveGraphController`): 모니터의 관계 상태를 `Prediction`의 간선 마스킹에 실시간 반영하고 계획 행동 변경률을 추적한다.
- `loop.py` (`ContinuousPlanningLoop`, `save_v06_checkpoint`, `load_v06_checkpoint`): `Observe -> Predict -> Plan -> Act -> Collect Experience -> Validate Relations -> Update Graph Usage -> Plan Again` 연속 루프와 무결성 해시 기반 체크포인트 저장·복구를 수행한다.
- `experiment.py`: 조건 A(Node-only), B(v0.5 고정 그래프), C(v0.6 정적 관계 검증·마스킹), D(v0.6 온라인 관계 재검증·적응형 그래프) 비교 실험을 수행한다.
- `inspect.py`: 실험 요약 및 관계 전이 이력을 조회한다.
- `build.py`: 재현 가능한 소스 및 결과 ZIP 패키지와 SHA-256 매니페스트를 생성한다.

## 실행 방법

```powershell
# Windows PowerShell
.\run_v06.ps1 -Mode All
```

```bash
# Linux / macOS
python -m pytest -q track_b_v06/tests/test_v06_online.py
python -m track_b_v06.experiment --out results/v06_pilot --pilot
python -m track_b_v06.experiment --out results/v06_confirm
python -m track_b_v06.inspect --summary results/v06_confirm/v06_comparison_summary.json
```
