# ProtoMind-OMEGA v4.0 DKI

H-OMEGA-DKI-001 · CPU DEV · Neon · 2026-11-29 KST

Core가 관측에서 얻은 설명을 질문에 이용할 때 미래 학습이 개선되는지를 시험한다. 경쟁 가설은 관측에서 추정한 미래 사용분포만으로 같은 행동을 고를 수 있다는 것이다. 독립 경로에서 학습된 비선형 표현, 두 행동이 필요한 관측, 공통 오류 이후의 특징 형성, 누적 재사용 비용도 검증한다.

- [결과와 등록 기준](RESULTS_KO.md)
- [선행 EDI 감사](AUDIT_V39_KO.md)
- [수학, 구현 가정, 식별 조건](MATH_KO.md)
- [연구 원장 및 능력별 판정](RESEARCH_LEDGER_KO.md)
- [주 사전등록](OMEGA_V40_DKI_DEV_CONTRACT.json) · [기전 후속](FOLLOWUP_DEV_CONTRACT.json) · [재사용 후속](REUSE_DEV_CONTRACT.json)
- [공식 보존 폴더](https://drive.google.com/drive/folders/1a3rgolOJivH9ONSw0We-l2dLe9vUnXnt)

`core.py`가 Gaussian belief·판정·적분을 관리한다. `linear.py`, `dynamic.py`, `novel.py`, `monitor.py`가 환경·획득·평가를 관리한다. `runner.py`는 계약에 등록된 DEV 실행만 허용한다. 보고서에서 양수는 개선 방향이다. 원시 파일에는 실제 행동과 관측 순서, 운영 상태, CPU 계측, 비용 곡선, 평가용 출처가 포함된다. `evidence`에는 보관된 원본 ZIP, 요약, 효과 CSV, 플롯 및 SHA-256 매니페스트가 있다.

## 재현

Python 3.13.2, NumPy 2.5.3, SciPy 1.18.1, matplotlib 3.11.2에서 실행했다. Windows에서 IANA 시간대 데이터가 없으면 Python의 tzdata가 필요하다. 이 폴더에서 고유 ID와 새 출력 경로를 사용한다.

```powershell
python runner.py cal verifyCal001 --output ./scratch
python runner.py exp verifyExp001 --output ./scratch
python runner.py rep verifyRep001 --output ./scratch
python runner.py rep verifyWitness001 --witness-only --output ./scratch
python analyze.py ./scratch/verifyRep001 ./scratch/rep-summary.json
python plot_cost.py ./scratch/rep-summary-curves.csv ./scratch/cost.png
```

중단 시에는 같은 코드, 실행 옵션, 출력 위치의 기존 실행 ID에 `--resume`을 추가한다. root 경계 이후 이어서 실행한다. 실제 운영 상태가 이어지는지는 별도 정지 배터리가 검증한다. 보관물 검증은 아카이브에서 `runs/`를 꺼내고 v3.9 원본이 있는 폴더를 제공한다.

```powershell
python verify.py ./archived/runs ./lineage ./scratch/readback.json
```

`novel.py`의 rank-one 특징은 학습 가능한 사전 구조다. `reuse.py`는 주 개발 결과의 표현 기준 통과에서만 열렸다. `mechanism.py`는 새 DEV 후속 계약을 사용한다. 원본의 봉인 root와 v4.0 예약 root는 모두 제외한다.
