# ProtoMind-OMEGA v3.3 BKU

Budgeted Knowledge Utility · H-OMEGA-BKU-001 · 2026-11-28 KST

[최종 보고서](RESULTS_KO.md) · [연구 원장](RESEARCH_LEDGER_KO.md) · [수학 명세](MATH_KO.md) · [Drive 보존](https://drive.google.com/drive/folders/18dWObCKksGh77MPO8JQGY2sYnDmmU-Iv)

LUK NumPy CPU 생애 코어에 Window32 기반 및 새 자식 한정 인증을 연결했다. 원시 ZIP과 체크포인트 ZIP은 이 디렉터리 아래 `runs/`를 복원한다. 실행 입력 아카이브는 `sha256/<digest>/<repository path>`에 원래 바이트를 담는다. 실행은 새 디렉터리를 생성하며 기존 DEV 원시 결과와 동결값은 그대로 보존한다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
py src/audit_bku.py
py src/life_bku.py calibration bkuCal001
py src/life_bku.py exploration bkuExplore001
py src/life_bku.py replication bkuRep001
py src/life_bku.py null bkuNull001
py src/utility_bku.py
py src/inquiry_bku.py
py src/regional_bku.py
py src/principle_bku.py
py src/diagnose_bku.py
py src/analyze_bku.py
py src/verify_bku.py
py src/plot_bku.py
```

목표 교정을 다시 실행할 때는 동결 목표가 없고 기존 `runs/`가 없는 독립 작업 트리를 사용한다. 대응 검사 및 이전 체크포인트 읽기의 Torch는 운영 학습과 별개다. CPU 시간에는 Windows process clock의 해상도 및 머신 차이가 반영된다.
