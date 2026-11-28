# ChatGPT 독립 감사 인계

2026-11-29 KST · Research 006 · 준비 패키지. [연구 상태](STATUS_LEDGER_KO.md)

## 산출물

| 확인 항목 | 근거 |
|---|---|
| 최대 차이와 경쟁 가설 | [교차 실행 분석](CROSS_RUNTIME_ANALYSIS_KO.md), `ARCHIVE_DELTA.json`, `RUNTIME_REPLAY.json` |
| 기존 알고리즘 전달 및 시험 | [SR 독립 평가 계약](SR_INDEPENDENT_CONTRACT_KO.md) |
| 새 사실과 미래 검증의 시간순 분리 | [정보 경계](PREQUENTIAL_BOUNDARY_KO.md) |
| 판단 유보, 탐색 가치, 새 설명의 반증 기준 | [이론 보고서](ABSTENTION_AND_INFORMATION_KO.md) |
| 경험수·검정력·Kaggle CPU | [예산 및 최소 실행기](EXECUTION_BUDGET_KO.md) |
| 패키지와 가드 | `SHA256_MANIFEST.json`, `PREPARATION_CHECKS.json`, `prepare.py` |

## 확인 순서

1. 동결 사전 등록 커밋 `4ddaf318771d44cde665f77e4b5ab8d2cac7bd65`와 prereg SHA-256 `9bdbe93a3e71dbe90ea8e6afeb168127a4d40cb366709920d78ae08dfb35f6fd`를 확인한다. 기존 코드·결과는 `fc6526cb39323b744a30ac6ad8b1b60c9bd6a6dc` 원본과 대조한다. 첫 감사에서 ChatGPT가 독립 NumPy/SciPy 결과 및 등록 PASS를 재현했다. 이번 민감도는 동결 selector의 재사용이며 독립 과학 확증과 구분한다. [동결 계약](https://github.com/9terry-student/ProtoMind-Growth/blob/4ddaf318771d44cde665f77e4b5ab8d2cac7bd65/docs/protomind-next/rev4-unified/selective-reuse/SR_DEV_1_PREREGISTRATION_KO.md) [독립 원시 재계산](https://github.com/9terry-student/ProtoMind-Growth/blob/903387c0bc950fcaf488c793e8d9c8e93c73ddaf/docs/protomind-next/rev4-unified/selective-reuse/SR_DEV_1_CHATGPT_INDEPENDENT_RAW_RECOMPUTATION_KO.md)
2. Drive에서 LEVEL, A3의 분할을 각각 번호 순으로 이어 외부 ZIP 및 모든 내부 SHA-256을 대조한다. R4-1 ZIP의 SHA-256도 확인한다. Drive의 원래 SR DEV arrays 분할을 다시 내려받을 필요 없이, 이 작업의 분석은 LEVEL/A3/R4-1로 재현 가능하다. 체크포인트와 raw 파일은 준비 ZIP에 재배포하지 않는다. [LEVEL Drive](https://drive.google.com/drive/folders/1OiXddGlXPDxVW4Fw3uaP7gMaQunTQJvj) [A3 Drive](https://drive.google.com/drive/folders/12dv5EwVZWdGym9B-CrF2l7VzY3tTvhQy)
3. 원본 R4-1 ZIP에서 `source/` 부분만 별도 경로에 풀고 리포트 ZIP에 내장된 `R006_INTERNAL_LEVEL_DIAGNOSTIC_PACKAGE.zip`을 별도 경로에 푼다. 2.10/2.11 각각 같은 호스트의 FP64 단일 스레드, 동일 bank, 동일 체크포인트에서 실행한다. Kaggle에서 필요한 작업도 아래의 고정 관측 DEV 1셀만 먼저 실행한다. 일반 world builder 및 seed registry는 이 환경에서 필요하지 않다.
4. 선택 민감도 대조에서 `archive_delta.py`의 첫 진단은 효과만 교체하고 절대 수준은 원래 값이다. 두 번째 진단은 LEVEL 소스 명령 `python -m r006lvl.levels`로 W1:276001/2/5/7/8만 Torch 2.10.0+cpu, NumPy 2.1.3에서 재추출한 디렉터리를 `--replay-dir`에 전달한다. 각 파일의 메타데이터와 A3와의 일치를 확인해야 계산한다. 공식 16개 job의 11/16은 원래 ZIP에서 나온 값이다.
5. `self-test`의 logical chronology는 고정 상수 fixture다. 실제 세계에서 새 정보를 얻었다는 기록은 아직 없다. 실험 동결·신규 환경 접근·승인이 각각 있었는지를 따로 확인하고, 아카이브 민감도와 실제 온라인 선택을 분리한다.

## 최소 명령

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python prepare.py verify SHA256_MANIFEST.json
python prepare.py self-test
python prepare.py budget
python prepare.py power

# Existing observed DEV archive only. These are local names for authenticated copies.
python target_replay.py R41.zip extracted_r41/source extracted_level r210
# On the same host with only the wheel changed:
python target_replay.py R41.zip extracted_r41/source extracted_level r211 \
  --reference r210/trace.pt --archived-parents
python archive_delta.py LEVEL.zip A3.zip analysis.json --source extracted_level --sr frozen_sr_dev
# Optional observed sizing, with the original 32 probes viewed four times:
python benchmark_observed.py R41.zip extracted_r41/source extracted_level
```

`frozen_sr_dev`는 기존 selective-reuse 코드 디렉터리다. `--sr`은 준비 디렉터리가 원래 코드 디렉터리 아래 배치된 Git 구조에서 생략할 수 있다. 런타임 진단 출력 디렉터리는 기존 파일을 보호하도록 새 경로를 요구한다. `--archived-parents`는 보관된 관측 DEV parent만 읽는다. 미래용 seed/apply entry point는 이 패키지에 없다.

## 다음 감사의 미해결 근거

- 최초 역사적 G2/T24 raw 계수 차이의 primitive와 당시 Kaggle CPU/스레드/dispatch 상세를 격리한다. 다섯 실패 건 중 최대 K2 설명은 전달 경로를 재현했고, 나머지 실패 셀의 동일 원인은 아직 확정하지 않았다.
- 최초 prospective 평가에서 G별 번들 hash, 독립 시간 영수증·접근 범위, 완전한 원장, frozen 8개 모델 목록, 희귀 조건의 환경 분모와 판정기 검정을 확인한다. 제안 임계값, 480환경 설명, 비용과 통계 가정은 동결 협의의 대상이다.
- 별도 승인 범위는 user 승인 후 검증한다. E1, 판정 변경, 새 환경과 능동 탐색은 현재 권한과 구분한다. [FM-C3 E1 원문](https://drive.google.com/file/d/1BaAVVHAYlg62VgfAaSW1hPJXyDf7SJEL/view)
