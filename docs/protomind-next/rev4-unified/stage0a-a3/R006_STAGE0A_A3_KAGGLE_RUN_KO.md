# Kaggle CPU 실행 지침

1. 기존 비공개 Dataset에 원본 R4-1 ZIP 또는 세 조각을 준비한다. 원본 파일명은 PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip, 크기는 1,051,736,820 bytes, SHA-256은 0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e이다. 분할 자료는 이 파일명 뒤에 .part01, .part02, .part03이 붙은 세 파일을 같은 경로에 둔다. 매니페스트와 실행 소스는 노트북에 내장되어 있다. 분할 복구에는 약 1.05 GB의 추가 작업 디스크 공간이 필요하다.
2. R006_STAGE0A_KAGGLE_CPU_A3.ipynb를 가져오고 **Accelerator: None**을 확인한다. 비공개 Dataset을 연결하고 PROCS=4, MILESTONE='off' 설정으로 실행한다. 후보 Dataset 경로가 여럿이면 설정 셀의 DATASET_DIR에 선택한 폴더를 지정한다. 다른 Kaggle Input은 필요 없다.
3. Run All을 한 번 실행한다. 원본·소스 SHA 검증과 자체검증 이후 동일 실행 안에서 W1/W2 276001 카나리를 검사한다. 통과하면 이어서 나머지 14개 작업을 수행한다. 실패하면 상세 로그와 함께 HOLD로 멈춘다.
4. Outputs에서 마지막 셀이 출력한 현재 실행 ZIP을 내려받고 표시된 SHA-256을 독립적으로 비교한다. ZIP의 STAGE0A_STATUS.json, RESULTS_MANIFEST.json, steps.json을 먼저 확인한다. 과학 판정이 생성된 경우 STAGE0A_VERDICT.json도 검토한다. verify/selftest 실패나 부분 실행이면 해당 ZIP과 로그를 보존한다.
5. 이 절차는 고정 체크포인트를 읽기 전용으로 평가한다. 같은 실행의 카나리 파일은 그대로 사용한다. 재실행은 고유 작업 경로에서 독립적으로 시작한다.

로컬 CLI는 소스 ZIP을 별도 디렉터리에 풀고 해당 경로에서 실행한다. Python 3.11 이상과 NumPy·SciPy·CPU PyTorch가 필요하다. 해당 환경의 통과 여부는 카나리로 확인한다.

~~~text
python -B -m stage0a.run_all --raw PATH_TO_ORIGINAL_ZIP --work NEW_RUN_PARENT --procs 4 --milestone off
python -B -m stage0a.run_all --parts DIRECTORY_WITH_THREE_PARTS --work NEW_RUN_PARENT --procs 4 --milestone off
~~~

로컬에서 카나리만 재검증할 때는 위 명령에 --canary-only를 붙인다. 전체 과학 판정은 생성되지 않는다. 합성 장애 검사는 python -B test_a3_faults.py --out A3_SYNTHETIC_FAULT_RESULTS.json 으로 실행한다.
