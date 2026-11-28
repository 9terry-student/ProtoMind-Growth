# ProtoMind-OMEGA v3.4 · Compositional Structure Induction

H-OMEGA-CSI-001 · Neon · 2026-11-28 KST

[최종 결과](RESULTS_KO.md) · [수학 명세](MATH_KO.md) · [BKU 감사](V33_AUDIT_KO.md) · [연구 원장](RESEARCH_LEDGER_KO.md) · [Drive 보존](https://drive.google.com/drive/folders/1zSow53k9JilXFA_CRGgDdvdGlnMApBtb)

NumPy 2.5.3 CPU float64로 실행했다. 선형 감사에서는 BKU의 원래 초기화·시뮬레이터를 읽고 주 연구는 시계열 구간과 선형대수 연산을 사용했다. ZIP을 풀면 연구 디렉터리의 `runs/`에 원시 자료 및 체크포인트가 놓인다. `CSI_SOURCE_INPUTS.zip`의 `sha256/<digest>/<repository-path>`는 각 실행에 쓰인 바이트를 보존한다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
py src/audit_csi.py
py src/linear_csi.py calibration csiLinearCal001
py src/linear_csi.py replication csiLinearRep001
py src/life_csi.py calibration csiCal001
py src/life_csi.py exploration csiExplore001
py src/life_csi.py replication csiRep001
py src/inquiry_csi.py
py src/guard_csi.py
py src/timing_csi.py
py src/resource_csi.py
py src/analyze_csi.py
py src/verify_csi.py
py src/plot_csi.py
```

새 작업 트리에서 기존 `runs/`를 복원한 경우는 처음 두 교정과 운영 실행을 건너뛰고 분석과 검증을 실행할 수 있다. 독립 교정을 실행할 때는 동결 목표가 없는 별도 작업 트리를 사용한다. 첫 inquiry의 읽기 실패는 이미 종료됐으며 실패 해시와 원본은 별도 보존했다. CPU 시간은 플랫폼의 해상도 및 스케줄에 따라 변할 수 있다.
