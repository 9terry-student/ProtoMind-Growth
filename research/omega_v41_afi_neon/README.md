# ProtoMind-OMEGA v4.1 AFI

H-OMEGA-AFI-001 · CPU DEV · Neon · 2026-11-29 KST

경험에서 학습한 함수가 지속 세계에 대한 미경험 개입 예측과 후속 학습에 실제로 쓰이는지 시험한다. 강한 원천 대응 직접 학습, 같은 계산의 평탄 구현, 기능 차단·교체·복원, 독립 반례 형성 및 실제 정지를 비교한다.

- [결과](RESULTS_KO.md) · [수학 명세](MATH_KO.md) · [v4.0 추가 감사](AUDIT_V40_KO.md) · [연구 원장](RESEARCH_LEDGER_KO.md)
- [주 사전등록](OMEGA_V41_AFI_DEV_CONTRACT.json) · [보정 잠금](CALIBRATION_LOCK.json) · [실제 정지](LIFETIME_DEV_CONTRACT.json) · [기전·탐구](MECHANISM_DEV_CONTRACT.json)
- [Drive 보존 폴더](https://drive.google.com/drive/folders/1ZWleCgMaXWKI2Q_sC-PpmG8F1M1Lkllc)

`world.py`는 숨은 지속 전이와 실제 관측을 생성한다. `core.py`의 학습 경로는 관측, 행동, 수치 인터페이스를 입력받는다. `main_study.py`는 학습된 제어 함수, kernel, 다중과제, 실제 호출과 분기를 시험한다. `formation.py`는 참 경계를 받지 않는 연속 창에서 동일 관측·용량·승인을 맞춘다. 각 root의 evaluator 자료는 Core API로 역전달하지 않는다.

## 재현과 기록

Python 3.13.2, NumPy 2.5.3, SciPy 1.18.1 및 단일 BLAS CPU thread를 사용했다. CPU 플롯은 matplotlib 3.11.2로 생성했다. Windows에서 IANA 시간대 파일이 없으면 tzdata가 필요하다. 아래는 현재 디렉터리에서 실행하는 예다.

```powershell
python runner.py cal newCal001 ./out
python runner.py exp newExp001 ./out
python runner.py rep newRep001 ./out
python runner.py rep newWitness001 ./out --witness
python analysis.py ./out/newRep001 ./out/newRep001-summary.json
python lifetime.py ./out/newRep001-summary.json ./out/newLife001
python mechanism.py ./out/newRep001-summary.json ./out/newLife001/COMPLETE.json ./out/newMechanism001
```

미완료 실행을 이어갈 때는 동일 ID와 명령에 `--resume`을 붙인다. 이전 실패와 미완료 패킷은 유지한다. 실제 환경과 Core 체크포인트의 분기 검증은 별도 Witness에 있다.

게시된 원시 ZIP을 같은 폴더에 풀면 공통 `runs/` 경로 아래 전체 실행이 합쳐진다. 동일 이름의 provenance와 COMPLETE는 각 분할 ZIP에서 같은 바이트를 보존한다. `python verify.py <runs> <new-output.json>`은 공식 실행 ID들의 원본 SHA-256, 좌표 변환, 정확 복원 및 보호 집합을 다시 검사한다. `evidence/SHA256_MANIFEST.json`은 Git 및 Drive 고정 산출물에 대응한다.
