# Kaggle CPU 실행 및 재개

## 지금 확인할 수 있는 단계

1. `SRPD_V3_KAGGLE_OFFICIAL.ipynb`를 Kaggle로 가져온다. CPU, Internet Off를 설정한다.
2. 기존 Dataset을 연결한다. 기본 탐색 경로는 `/kaggle/input`과 `/kaggle/working`이다. 다른 경로가 필요한 경우에만 `EXTRA_INPUT_ROOTS`에 추가한다.
3. `STAGE="VERIFY"`와 `OFFICIAL_APPROVAL_SHA256=None`을 유지하고 Run All을 누른다. 노트북은 내장 패키지, 실제 worker 지문, R41, TAU, 기존 QUALIFY 증거를 확인하고 진단 ZIP과 SHA를 만든다.

원본 R41 ZIP은 working에 둔 채 사용한다. SHA가 같은 BIN과 `.zip.part01` 또는 `.bin.part01`부터 연속한 분할 파일을 인식한다. TAU가 자동 해제됐다면 동결 NPZ 48개를 개별 검증해 canonical ZIP을 만든다. 바이트가 다른 동명 TAU 파일은 충돌로 중단한다. QUALIFY 결과 ZIP과 원본 경로를 유지한 추출본 모두 가능하다.

## 독립 감사 이후

1. 독립 감사자가 정확한 패키지 digest와 inheritance SHA에 대한 PASS를 확정한 `SRPD_V3_INDEPENDENT_AUDIT.json`과 그 SHA-256을 확보한다. 배포 템플릿의 기본값은 PENDING이다.
2. 사용자 컴퓨터에서 패키지 ZIP, inheritance, 독립 감사 및 기존 `SRPD_QUALIFY_APPROVAL.json` 원본을 준비한다. `python SRPD_MAKE_OFFICIAL_APPROVAL.py --audit-sha256 <감사파일-SHA256>`을 실행하고 기존 nonce를 비표시 프롬프트에 입력한다. 동일한 파일명으로 승인 JSON을 이미 발급했다면 도구가 덮어쓰기를 거부한다. nonce는 기존 commitment에 맞아야 한다.
3. `SRPD_OFFICIAL_APPROVAL.json`을 다른 승인·감사 JSON과 함께 비공개 Kaggle 입력으로 연결한다. OFFICIAL 승인 JSON에는 실행 시 필요한 기존 nonce reveal이 포함된다. 이 파일과 nonce 원본은 GitHub, Drive, 공개 Notebook, 공개 Dataset 또는 결과 ZIP에 공유하지 않는다.
4. 노트북의 첫 설정 셀에 도구가 출력한 OFFICIAL 승인 SHA-256을 넣고 `STAGE="OFFICIAL"`을 선택한다. CPU와 Internet Off로 Run All을 실행한다. `RUNTIME_MISMATCH_HOLD`이면 현재 런타임에서 중단한 증거를 보존한다.

기존 Kaggle working을 이용하려면 `SRPD_V3_CURRENT_SESSION_ONE_CELL.py`의 전체 내용을 기존 세션의 새 코드 셀에서 실행하거나, 업로드한 파일을 같은 세션에서 읽어 실행한다. 파일 상단 설정은 노트북 첫 셀과 같다.

## 결과와 재개

- 실행 중 화면에는 현재 단계, 확인된 환경 수, 활성 worker, CPU·wall 사용량 및 최근 checkpoint를 표시한다. 모든 환경 검증을 마친 뒤 분석 파일을 생성한다.
- 같은 세션 재개는 기존 `SRPD_V3_OFFICIAL_WORKSPACE/state`와 동일 승인·fingerprint·shard 수를 그대로 사용한다. 새 세션 재개는 기존 `SRPD_OFFICIAL_RESULTS.zip`, `SRPD_OFFICIAL_CHECKPOINT_KEYS.zip`, 두 SHA를 `RESUME_BUNDLE`에 지정한다. 같은 승인 파일과 원본 입력을 연결한다.
- 공개 감사에는 결과 ZIP과 SHA를 쓰고, 재개용 키 ZIP은 비공개로 보관한다. 환경·세계 원장과 서명, oracle 접근, 평가 원자료와 store, root manifest, 무결성 및 누적 예산이 결과에 결합된다. 승인 JSON은 결과에 넣지 않는다.
- 종료나 예산 중단 시 남은 자원량과 검증된 완료 환경을 보존한다. Kaggle가 프로세스를 즉시 종료하면 마지막 ZIP이 생성되기 전에 끊길 수 있다. 같은 working의 원자적 checkpoint와 예산 원장은 정상 종료 시점 이전까지 복구 자료로 남는다.
