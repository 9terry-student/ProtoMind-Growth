# SRPD OFFICIAL V3 · Research 006

V3는 PM-ASTRA의 경험 기반 선택적 재사용을 위한 64환경 실행 후보입니다. 배포 노트북은 `VERIFY`, 실행 승인 SHA는 `None`입니다. 공식 실험은 `NOT_EXECUTED`, 범용 런타임은 `CROSS_RUNTIME_HOLD`입니다.

계승한 V2 등록 파일 99개를 바이트 단위로 유지했습니다. 실행기는 새 자격 계승 브리지와 승인 게이트를 사용하며, PD-H4에 AMD-1을 적용하고 GR04를 병행 계산합니다. 패키징 및 통계의 독립 감사에는 `QUALIFICATION_INHERITANCE_RECORD.json`, `SRPD_V2_TO_V3_SOURCE.diff`, `SRPD_V3_EVIDENCE_MANIFEST.json`이 필요합니다.

실행 ZIP, 노트북, 단일 셀 및 원시 시험 자료는 Drive 릴리스에 있습니다. 실제 Kaggle QUALIFY ZIP과 사용한 입력 도구는 원본 그대로 별도 보존했습니다. [V3 Drive 릴리스](https://drive.google.com/drive/folders/1xb761dBqGXZuEQJ9vTw3R8tqNlzBW5iE), [V2 QUALIFY 원본 증거](https://drive.google.com/drive/folders/1e-KPlo7tc0K83aDMp14FkHTq84M_fFI_).

## 재현

- 빌드에는 계승한 V2 ZIP, `QUALIFICATION_EVIDENCE_RECHECK.json`, `qualify_members.json`, AMD-1 채택 기록이 필요합니다. `python build_release.py --help`를 참조합니다.
- `overlay/srpd_v3_recheck.py`는 V2 `srpd` 경로를 `PYTHONPATH`에 두고 실제 배포 전의 보관 증거를 재검증합니다. 모델과 세계를 실행하지 않습니다.
- `test_v3.py`는 압축 해제한 V3 `srpd` 경로를 `PYTHONPATH`에 지정하고, `SRPD_REGRESSION_EVIDENCE`에 추출한 QUALIFY 트리, `SRPD_REGRESSION_RELEASE`에 배포 파일 경로를 지정해 Linux에서 실행합니다. `mock_notebook.py`는 로컬 Kaggle 경로에서 실제 배포 셀을 실행합니다.
