# ProtoMind-OMEGA v3.0 · Stateful Functional Knowledge

H-OMEGA-SFK-001 · Neon · 2026-11-28 KST

[결과와 판정](RESULTS_KO.md) · [수학 명세](MATH_KO.md) · [v2.9 독립 감사](V29_AUDIT_KO.md) · [연구 원장](RESEARCH_LEDGER_KO.md) · [Drive 보존 폴더](https://drive.google.com/drive/folders/1_2P2t6FjGBWUNsxhWMKEZF_AHnV-d7tQ)

PyTorch 2.12.1+cpu, Python 3.13.2, NumPy 2.5.3에서 실행했다. 작업에 등록된 DEV root만 허용된다. raw JSON 및 체크포인트 ZIP을 재구성하려면 이 디렉터리에서 각각 풀어 `runs/<run-id>` 아래에 놓는다. SOURCE_INPUTS의 `sha256/<digest>/<repository-path>`는 실행 바이트를 보존한다. 줄바꿈이 바뀐 체크아웃에서 원 실행 provenance를 비교할 때 해당 아카이브의 바이트가 필요하다.

```powershell
py src/verify_sfk.py
py src/analyze_sfk.py
py src/checkpoint_sfk.py
```

새 DEV 재현에서 같은 계약·실행 바이트와 고정 목표를 사용한다. 보존된 raw 결과가 없는 새 체크아웃에서 실행할 명령은 다음과 같다.

```powershell
py src/run_sfk.py calibration sfkCal001
py src/run_sfk.py exploration sfkExplore001
py src/run_sfk.py replication sfkRep001
py src/run_sfk.py life sfkLife001
py src/followup_sfk.py chain
py src/followup_sfk.py latency
py src/handoff_sfk.py natural
py src/handoff_sfk.py repairreg
```

회귀 실험과 감사는 저장소의 v2.6–v2.9 구현을 사용한다. 결과 폴더는 덮어쓰지 않는다. CPU 시간은 시스템에 따라 변하며 Windows의 프로세스 시간 해상도를 포함한다.
