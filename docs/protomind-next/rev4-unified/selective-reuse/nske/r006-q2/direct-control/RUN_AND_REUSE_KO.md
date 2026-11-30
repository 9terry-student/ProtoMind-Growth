# Q2 8환경 공용 실행 및 보관 입력 재사용

`Q1_REUSE_FOLLOWUP`의 8개 식별자·분기·각 원본 SHA는 동결 배정 파일을 기준으로 한다. family마다 모델 276001 한 개와 고정 TEST probe 8개를 사용한다. 동일 작업 디렉터리에 Q1/P와 신규 파일이 덮어쓰이지 않도록 별도 output을 쓴다. [배정 원장](raw/q1/input/ASSIGNMENT.json)

## DEV 재현

`PACKAGE`는 Q1 동결 SRPD V3 패키지의 압축 해제 경로, `DEV`는 상위 Q2의 `raw/windows`다. `THETA`에는 R41 ZIP의 각 `jobs/<family>_276001_Rev4_LCEBOF/w80_theta.pt`를 `<family>_theta.pt`로 둔다. 그 멤버의 SHA는 기존 DEV 입력 원장의 `theta`를 따른다. 보관 P와 같은 Windows PyTorch/NumPy 조합으로 DEV를 이어 실행한다.

```sh
python -X utf8 -B direct_run.py --package PACKAGE --dev DEV --theta THETA --out OUT_DEV --envs W1_276001 W1_276002
python -X utf8 -B direct_run.py --package PACKAGE --dev DEV --theta THETA --out OUT_DEV --envs W2_276001 W2_276002
python -X utf8 -B direct_run.py --package PACKAGE --dev DEV --out OUT_DEV --merge
python -X utf8 -B budget.py --dev DEV --comparison OUT_DEV/DEV_COMPARISON.json --out OUT_DEV/DEV_COST_AND_EFFICIENCY.json
```

첫 두 호출은 같은 output에서 서로 다른 환경을 맡는다. 병합은 네 환경이 완료된 뒤 한 번 실행한다. 경계 단위 시험은 `Q2_FROZEN_PACKAGE` 환경변수에 패키지 경로를 지정한 다음 `python -X utf8 -B -m unittest -v test_direct`로 실행한다.

## 로컬·Kaggle·Colab 공용 명령

`INPUTS`는 준비된 8환경 공용 입력 디렉터리다. 이미 제공한 `raw/q1/input`을 복사해 사용하거나, Q1 원본 ZIP 네 개와 `INVENTORY`를 사용해 같은 자료를 한 번 스테이징한다. 아래 코드의 `DEV_PROVENANCE`는 상위 Q2의 `raw/INPUT_PROVENANCE.json`이다.

```sh
python -X utf8 -B followup.py --inputs INPUTS stage --package PACKAGE --archives Q1_ARCHIVES --inventory INVENTORY
python -X utf8 -B followup.py --inputs INPUTS forecast --package PACKAGE --out OUT
python -X utf8 -B followup.py --inputs INPUTS merge --out OUT
```

현재의 `forecast` 호출은 `SKIP_MISSING_ARCHIVED_SUPPORT`를 표시한다. `merge`가 읽는 `*.evaluator.npz`에는 보관 P와 GL256이 들어가고, 모델이 읽는 `*.public.npz`에는 마스킹 prefix와 action quadrature만 들어간다. Q1 순차 UPDATE나 새 oracle 계산을 호출하는 경로는 없다.

실제로 보관된 지원을 회수한 경우에는 환경별 원본 지원 NPZ의 키를 `S` 하나로 구성하고 배열을 FP64 `[3,16,24,3]`으로 보존한다. 지원 manifest는 환경 태그에서 `env`, `file`(manifest 기준 상대 경로), `sha256`, `archived_member`(출처), 배정 원장의 `store_sha256`를 가진 레코드로 매핑한다. 그때만 아래 명령에 해당 근거를 지정한다.

```sh
python -X utf8 -B followup.py --inputs INPUTS forecast --package PACKAGE --out SHARD_OUT --envs ENV1 ENV2 --theta THETA --dev-provenance DEV_PROVENANCE --support SUPPORT_MANIFEST
```

CPU 1 thread로 환경별 P/R/D_concat/D_reset을 같은 프로세스에서 계산한다. Kaggle/Colab에서는 공용 Drive 입력을 로컬 디스크로 복사하고 `--envs`의 목록을 겹치지 않게 나눈다. 런타임의 작업 디스크에 원자적으로 완료한 `<env>_m276001.forecast.npz`를 Drive 결과로 복사한다. 재개 시 기존 결과를 로컬 output에 놓으면 입력과 코드 식별자를 검사하고 완료 작업을 재사용한다. 마지막에는 8개 환경 파일을 한 `OUT`에 모아 한 번 병합한다. forecast 결과는 모델·지원·query·코드 digest, 계측, lineage에 묶인다. 병합 과정은 공통 P 가중치와 기존 GL256을 쓰고 보관 P의 위험 이동 6.25e−5와 역사적 node 오차 1e−8을 함께 보여준다. 누락과 수치 불일치는 별도 상태로 남는다.

현 8환경 입력에는 지원 배열이 없으며 추가 모델 실행 CPU는 0초다. 입력을 회수하면 예측·지원·쓰기·오프라인 작업을 포함한 계획값은 15 CPU분이다. Q2 DEV가 전제로 한 동결 원본과 Q1 봉인 데이터의 기존 검증 기록을 상속한다. [개발 계측](raw/DEV_COST_AND_EFFICIENCY.json)
