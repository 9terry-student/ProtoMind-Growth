# ProtoMind-OMEGA v2.7 Neon

이 디렉터리는 `research/omega_v26/krc001_neon/src`를 직접 상속한다. 결과와 능력별 판정은 [RESULTS_KO.md](RESULTS_KO.md), 실행 ID별 작업과 출처는 [RESEARCH_LEDGER_KO.md](RESEARCH_LEDGER_KO.md)에 있다.

- `CPU_DEV_RAW.zip`에는 작업별 JSON, 실행 provenance 및 완료 영수증이 있다. 기존 코드 경로에서 평가기가 재생성하는 학습 궤적의 해시와 질문 기록을 포함한다.
- `SOURCE_INPUTS.zip`은 각 결과가 참조하는 정확한 입력 바이트를 SHA-256으로 주소 지정한다. 플랫폼별 Git 줄바꿈 변환을 거쳐도 원래 바이트를 확인할 수 있다.
- `SHA256_MANIFEST.json`은 배포 파일과 압축 내부 원시 작업을 검증한다. Git의 텍스트 줄바꿈이 바뀌면 `sha256_lf`로 확인한다.
- `reports/summary_v27.json`은 대응 root 효과와 자원 집계를 담는다. `reports/v26_archive_verification.json`에는 원본 검증 및 F2 재현 결과가 있다.

Python 3.13.2와 PyTorch 2.12.1+cpu를 사용했다. 저장소 루트에서 다음 명령을 실행할 수 있다. 압축을 이 연구 디렉터리에 풀면 이미 보존된 실험을 재실행하지 않고 요약을 계산할 수 있다.

~~~powershell
py research/omega_v27_neon/src/verify_v27.py
py research/omega_v27_neon/src/run_v27.py single replicateSingle001
py research/omega_v27_neon/src/run_v27.py rng replicateRng001
py research/omega_v27_neon/src/analyze_v27.py
~~~

나머지 등록 단계로 `timing`, `combine`, `regression`, `witness`, `audit`, `inquiry`를 사용할 수 있다. 원래 계보와 F2 정확 순서를 재현하는 `followup_v27.py`는 보존된 실행 ID를 참조하며 새 출력 디렉터리를 필요로 한다. 원시 JSON과 정확 소스 아카이브의 재생성에 사용하는 `package_v27.py`는 같은 ZIP 이름이 이미 있으면 종료한다.
