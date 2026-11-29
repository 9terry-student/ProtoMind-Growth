# ProtoMind-OMEGA v4.2 RPI

H-OMEGA-RPI-001 · Neon · CPU DEV · 2026-11-29 KST

세 개의 독립 경로를 같은 root 배터리에서 실행한다. `state.py`는 짧은 이력에서 구별되지 않는 실제 세계와 지속 기억을 시험한다. `growth.py`는 참 경계가 없는 연속 전사에서 실제 신규 상태 후보를 만들고 그 근거를 평가한다. `transfer.py`는 숨은 변환이 있는 센서에서 실제 관측 앵커를 맞추며, 학습된 부모·적응량·평탄 계산을 나눈다.

- [결과와 가설 판정](RESULTS_KO.md) · [연구 원장](RESEARCH_LEDGER_KO.md) · [수학 명세](MATH_KO.md) · [AFI·SFK 감사](AUDIT_AFI_SFK_KO.md)
- [주 사전등록](OMEGA_V42_RPI_DEV_CONTRACT.json) · [초기 동결](CALIBRATION_LOCK.json) · [지원 누락 수정](CALIBRATION_LOCK_V2.json)
- [독립 순서 후속](ORDER_DEV_CONTRACT.json) · [실제 정지 후속](LIFETIME_DEV_CONTRACT.json) · [Drive 원본](https://drive.google.com/drive/folders/1IAtxgTqi8YtPNI_2TQRfs7ObaaWRFrJP)

Python 3.13.2, NumPy 2.5.3, SciPy 1.18.1, PyTorch 2.12.1+cpu 및 단일 수치 thread를 사용했다. `transfer.py`는 같은 저장소의 AFI 동결 `core.py`를 비교 모델로 읽으며 AFI의 원래 환경은 생성하지 않는다.

```powershell
python runner.py cal newCal001 ./out
python runner.py exp newExp001 ./out
python runner.py rep newRep002 ./out
python runner.py rep newWitness002 ./out --witness
python analyze.py ./out/newRep002 ./out/newRep002.json
python order.py ./out/newExp001.json ./out/newOrder001
python lifetime.py ./out/newRep002.json ./out/newLife001
```

순서 후속의 탐색 요약은 `python analyze.py ./out/newExp001 ./out/newExp001.json`로 작성한다. 마지막 실제 정지 실험은 계약의 관문을 평가한다. 지원 누락 수정을 적용하기 전의 기록은 공식 `rpiRep001`에 일부 완료 원본과 실패 trace로 보존했다. 현재 동결 소스로 미완료 실행을 이어 실행할 때는 원래 ID에 `--resume`을 사용한다. 원본 아카이브를 같은 출력 폴더에 풀어 모든 `runs/`를 합친 후 `python verify.py ./runs ./READBACK.json`으로 공식 경로를 검증한다.
