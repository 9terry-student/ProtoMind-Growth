# ChatGPT 인계 — Unified K1 수치 보완 후보

FKC를 최상위 목표로 유지한다. 원래 R4-0 판정과 원래 R4-1 준비 실패는 별도 역사 기록이다. 이 후보의 공학 검증과 공식 DEV의 판정은 각각 기록한다. 공식 R4-1은 별도 실행 승인 전까지 HOLD다.

## 재현과 통합

1. 동일한 R4-1 실행기 검토 ZIP 및 분할 원시 자료를 확보하여 SHA-256을 먼저 확인한다. 원본 전체 SHA-256은 48aa4085e7f79061d414f58d4fbe85d3764ce95b651e372a3794c47aabcfb7b5다. verify_numeric.py에 raw/canary.zip을 펼친 경로, 동결 src, 원본 raw/diagnostics/prefix_diagnostic.json 및 R4-0 감사 ZIP의 extra_audit.json을 넘긴다. 검증기는 optimizer를 호출하지 않는다. [원본 실행기 검토 ZIP](https://drive.google.com/file/d/1kp5eoSgV7bZJnCuZ1TkgiahBS_PkoFjH/view) · [R4-1 원시 자료](https://drive.google.com/drive/folders/1r2yg1X6FF-NZB3u0MzXyqZRgQ5b343-l) · [R4-0 경계 입력 ZIP](https://drive.google.com/file/d/1MkwwgHr5ay2ZQhOSI_oszOw9kOquh4oB/view)
2. 같은 폴더의 stable_k1.py와 apply_candidate.py를 사용해 별도 디렉터리를 만든다.

        python apply_candidate.py path/to/PM_ASTRA_NEXT_REV4_R41_RUNNER_REVIEW_HOLD.zip new_candidate
        python new_candidate/test_verdict.py
        python new_candidate/run_r41.py --mode canary --action run --out new_b4_canary --workers 4

3. 설치된 수치 라이브러리와 CPU 장치, 스레드 등을 환경 원장에 고정한다. 원래 실패와 비교할 때 각 런타임의 FP64 결과를 원시 JSON에 별도로 남긴다. 지원 및 질의 배치 크기를 줄이면 수치 경로가 바뀔 수 있으므로 원래 16 laws ×32 probes ×5행을 유지한다. 새 산출물이 과거 evidence 경로와 같은 위치를 사용하면 중단한다.

## 동결 경계

- Unified 내부 K1의 NIG 계산에만 augmented QR과 직접 잔차를 적용한다. Native Rev31·K1Only에는 원본 경로와 bit parity를 유지한다. K1 상태 의존 연산자, 입력 정규화, EBOF 단계, prior, 구조군, covariance 봉인, loss, prefix 재가중, K2, parameter count 및 train/eval 상태를 각각 대조한다.
- 정상 부모 변형의 효과·로그밀도·AUC 및 영 부모는 동결 1e-12를 그대로 적용한다. Restore, 삭제, 직렬화, strict-null, 미래 관측의 영 차이는 원래 식으로 판단한다. K2 반올림 반례는 합성 경계로 보존한다. Wrong, Unrelated, Sham 및 Sham_OrthRot의 기능 구분과 후보 재훈련 후 gate를 재검증한다.
- Launcher는 worker 비정상 종료나 불완전·실패 판정에서 2를 반환한다. 원시 기록·HOLD·worker exit array·판정서를 남긴다. 정상 18-job 카나리 성공 및 의도적으로 기록한 worker 실패에서 각각 상위 종료를 확인한다. Linux에서 peak RSS를 보존하고, 지원하지 않는 플랫폼에서는 null로 기록한다.
- 실제 배포 장치에서 전체 B4를 재확인하고 source/environment hash를 동결한다. 프로세스 step2 중단 재개를 운영 검증으로 기록한다. 공식 144-job 승인은 이 문서에서 부여하지 않는다. 276001..276008 및 확인 시드에 접근하지 않고, 기존 R42와 B2/B3 등 HOLD를 유지한다.
