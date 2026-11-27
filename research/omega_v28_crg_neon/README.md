# ProtoMind-OMEGA v2.8 CRG

- [결과와 13개 능력 판정](RESULTS_KO.md)
- [v2.7 독립 감사](V27_AUDIT_KO.md)
- [인과 추정량과 경쟁 구조](MATH_KO.md)
- [개발 계약](OMEGA_V28_CRG_DEV_CONTRACT.json) 및 [후속 계약](OMEGA_V28_CRG_FOLLOWUP_CONTRACT.json)
- [연구 원장](RESEARCH_LEDGER_KO.md) 및 [SHA-256](SHA256_MANIFEST.json)

`CRG_CPU_DEV.zip`에는 root별 CPU 결과, 완결 영수증, provenance가 있다. `CRG_CHECKPOINTS.zip`은 첫 적격 부모 인증 및 첫 적격 출생의 복제 상태를 담는다. 상태를 적재하면 해당 포크에서 파라미터, Adam, Replay, 인증 evidence와 난수 상태가 복원된다. `CRG_SOURCE_INPUTS.zip`은 해시로 주소가 지정된 정확한 실행 입력 바이트다. 결과마다 사용한 소스 해시가 기록된다.

Python 3.13.2와 CPU PyTorch 2.12.1을 사용했다. 저장소 루트에서 재현할 수 있다.

~~~powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
py research/omega_v28_crg_neon/src/verify_v28.py
py research/omega_v28_crg_neon/src/run_v28.py main replicateMain --workers 8
py research/omega_v28_crg_neon/src/run_v28.py controls replicateControls --workers 7
py research/omega_v28_crg_neon/src/run_v28.py regression replicateRegress --workers 7
~~~

기록된 경로대로 `CRG_CPU_DEV.zip`과 `CRG_CHECKPOINTS.zip`을 이 연구 폴더에 풀면 `src/analyze_v28.py`를 실행할 수 있다. `src/followup_v28.py`는 `crgMain001`에 저장한 실제 출생 체크포인트를 사용하며, 각 복원 과정에서 정상군의 초기 8개 평가 점수가 기록과 일치하는지 검사한다. `src/package_v28.py`는 기존 ZIP을 덮어쓰지 않는다.
