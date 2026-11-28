# ProtoMind-OMEGA v3.7 MDI

H-OMEGA-MDI-001은 기능 변화의 판별, 불확실성 갱신, 과거 함수 재사용과 선택적 개정을 검증한 CPU 개발 연구다. [결과](RESULTS_KO.md) · [수학](MATH_KO.md) · [v3.6 독립 감사](AUDIT_V36_KO.md) · [연구 원장](RESEARCH_LEDGER_KO.md)

## 동결 계약 및 결과

- [주 CPU DEV 계약](OMEGA_V37_MDI_DEV_CONTRACT.json) 및 [신규 후속 계약](FOLLOWUP_DEV_CONTRACT.json)
- [주 재현](reports/mdiRep002_summary.json), [보정](reports/mdiCal001_summary.json), [최초 탐색](reports/mdiExp001_summary.json), [생성기 수정 후 탐색](reports/mdiExp002_summary.json), [독립 후속](reports/mdiFollow001_summary.json)
- [CPU와 경험 곡선](reports/CPU_EXPERIENCE_CURVES.csv) · [그림](reports/MDI_CPU_EXPERIENCE.png)

## 실행

저장소 루트에서 Python 3.13, NumPy 2.5.3, SciPy 1.18.1로 실행했다. 기존 ACI/SRI/CSI의 CPU 도구와 NumPy 경로를 사용한다. 사용자 지정 실행 ID가 이미 존재하면 종료한다. 기록을 다른 위치에 보존하거나 새 ID를 사용한다. 새 root나 봉인 옵션을 받지 않는다. 후속은 독립 계약의 고정 ID를 사용한다.

```text
python research/omega_v37_mdi_neon/src/run_mdi.py calibration mdiCalReplay001
python research/omega_v37_mdi_neon/src/run_mdi.py exploration mdiExpReplay001
python research/omega_v37_mdi_neon/src/run_mdi.py replication mdiRepReplay001
python research/omega_v37_mdi_neon/src/analyze_mdi.py mdiRepReplay001 <new-results-directory>/mdiRepReplay001_summary.json
python research/omega_v37_mdi_neon/src/followup_mdi.py
```

분석 출력 인자의 부모 디렉터리는 미리 만든다. 재현 분석은 같은 폴더에 `CPU_EXPERIENCE_CURVES.csv`도 쓰므로 비어 있는 출력 경로를 지정한다. 같은 입력으로 재실행할 때 실제 CPU 값 및 압축 원본 해시는 달라질 수 있다. 저장된 실험의 체크포인트 및 함수 보존은 분석기의 readback으로 검증한다.

## 원시 자료와 경로

보존 폴더에는 원장·계약·전체 보고서·기준 SHA 패치·실행 소스를 포함한 소스 ZIP, 완료 및 무효 실행을 포함한 CPU ZIP들, SHA-256 매니페스트가 있다. 각 CPU ZIP은 그 안의 `runs/<ID>` 상대 경로를 유지한다. NPZ에는 숫자 배열이 있으며 Python 객체 로드가 필요 없다. 생애 JSON에는 경보, 판정, 후보, 자원, 감독 및 개정 계보가 있다. 실제 행동은 각 전사의 action 또는 rows 배열에 있다. 신규 능동 자율 질문 실험은 통합 진입 기준 미충족으로 미실행이다. [Drive 연구 폴더](https://drive.google.com/drive/folders/1ykvD_zBUI_GOFalA1PF0J9yexlJgl7kk)
