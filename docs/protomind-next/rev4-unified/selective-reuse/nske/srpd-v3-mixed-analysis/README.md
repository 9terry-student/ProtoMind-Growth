# SRPD V3 혼합 런타임 독립 감사

## 재계산

Python 3.13.18, NumPy 2.1.3, SciPy 1.16.3과 cryptography를 Linux에서 사용했다. 원본 입력 폴더에는 네 결과 ZIP, V3 실행 패키지 ZIP, R41 ZIP, split plan, mixed runner, SPAWN_FIX wrapper, 원본 QUALIFY 및 OFFICIAL 승인 파일을 둔다. 승인 파일과 원시 증거에는 비공개 보관 위치를 사용한다. 작업 디스크는 입력 사본과 별도로 압축 해제 분량 약 7 GB가 필요하다.

```sh
python -B audit_mixed.py /private/inputs /private/new-audit-work /analysis --workers 6
python -B analyse_mixed.py /private/new-audit-work /analysis
python -B plot_mixed.py /analysis
```

감사 스크립트는 기존 승인으로 기존 root를 대조하고, 복사본에서 동결 검증 함수를 호출한다. 모델·세계·오라클·선택기·평가자 작업 프로세스를 시작하지 않는다. 검증 완료 환경의 체크포인트 사본만 통계에 넣는다. 선택 사항인 `--keys /private/per-env-keys`는 `<env_tag>/ledger.key`로 제공된 경우 저장된 reveal 영수증 HMAC을 독립적으로 검산한다. 원장 키, 승인 nonce, journal 원본은 산출물에 포함하지 않는다.

`SRPD_V3_MIXED_INTEGRITY.json`에 ZIP별 파일·CRC 인벤토리와 환경별 검증 상태가 있다. `SRPD_V3_MIXED_ANALYSIS.json`은 환경 단위 동결 판정과 사전 정의 보조 통계를 제공한다. `SRPD_V3_MIXED_RUNTIME_SENSITIVITY.json`의 런타임 비교와 그림은 탐색적이다. `SHA256SUMS.txt`는 게시 파일의 바이트를 검증한다.
