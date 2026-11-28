# ProtoMind-OMEGA v3.1 · Recursive Stateful Learning

Neon · H-OMEGA-RSL-001 · 2026-11-28 KST

[최종 판정](RESULTS_KO.md) · [수학 명세](MATH_KO.md) · [v3.0 감사](V30_AUDIT_KO.md) · [원장](RESEARCH_LEDGER_KO.md) · [Drive 보존 폴더](https://drive.google.com/drive/folders/138ZtpD-9g6AuP3gKeWQeUBHNj5bkL6mJ)

CPU PyTorch 2.12.1+cpu, Python 3.13.2, NumPy 2.5.3에서 실행했다. 실행 파일은 저장소의 SFK 소스와 v2.6 CPU provenance를 재사용한다. ZIP을 풀면 연구 디렉터리 아래의 `runs/<run-id>`에 raw와 checkpoint가 들어간다. `RSL_SOURCE_INPUTS.zip`의 `sha256/<digest>/<repository-path>`에서 정확한 실행 바이트를 읽을 수 있다. 체크아웃 줄바꿈 변환을 검증할 때 원본 실행 바이트 또는 매니페스트의 정규화 항목을 사용한다.

```powershell
py src/audit_rsl.py
py src/analyze_rsl.py
py src/verify_rsl.py
py src/plot_rsl.py
```

빈 실행 디렉터리의 CPU 재현 명령은 다음과 같다. 교정 재실행은 동결 목표 파일이 없는 별도 체크아웃에서 수행한다. 기존 동결 자료와 raw 결과는 원래 보존 위치에 둔다.

```powershell
py src/run_rsl.py calibration rslCal001
py src/run_rsl.py exploration rslExplore001
py src/run_rsl.py replication rslRep001
py src/run_rsl.py null rslNull001
py src/bottleneck_rsl.py
py src/selection_rsl.py
py src/rank_rsl.py
py src/deep_rsl.py
py src/rank_cost_rsl.py
```

각 child 프로세스는 PyTorch CPU 스레드 한 개로 실행한다. 실제 CPU 시간은 운영체제와 Python 환경에 따라 다르다. 해시와 증거는 관측된 공개 DEV 스냅샷을 가리킨다. 각 ZIP의 크기, 원본 및 내부 구성원의 해시를 [매니페스트](SHA256_MANIFEST.json)로 확인할 수 있다.
