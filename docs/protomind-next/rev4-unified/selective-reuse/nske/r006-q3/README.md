# Research 006 Q3 실행 및 원시 자료

기존 research checkout의 `r006-q2` 및 `direct-control` 경로를 함께 사용한다. `PACKAGE`는 동결 SRPD V3의 압축 해제 경로, `Q2_DEV`는 `r006-q2/raw/windows`, `R41_ZIP`은 R41 DEV 원시 ZIP이다. `THETA`는 R41의 W1/W2 모델 276001 w80을 각각 `W1_theta.pt`, `W2_theta.pt`로 둔 디렉터리다. 입력의 원본 SHA는 상위 Q2와 `raw/<env>/history.npz`에서 연결된다. `OUT`은 새 디렉터리다.

```sh
python -X utf8 -B experiment.py prepare --package PACKAGE --dev Q2_DEV --theta THETA --archive R41_ZIP --out OUT
python -X utf8 -B experiment.py forecast --package PACKAGE --theta THETA --out OUT --envs W1_276001 W1_276002
python -X utf8 -B experiment.py forecast --package PACKAGE --theta THETA --out OUT --envs W2_276001 W2_276002
python -X utf8 -B experiment.py score --out OUT
python -X utf8 -B evidence.py OUT
python -X utf8 -B -m unittest -v test_controller
```

forecast 호출 두 개는 서로 다른 환경을 맡는다. 환경별 NPZ는 원자 저장한다. 같은 입력과 코드에서 이미 완료한 forecast를 재사용한다.

| 파일 | 내용 |
|---|---|
| `history.npz` | 기존 지원, 보관 보정 사건, 보관 자식·부모, 동결 입력의 출처 |
| `world.npz` | 순차 provider의 잠재 관측 테이프, 가상 개입 계수, 동결 기준 예측 |
| `queries.npz` | TEST 마스킹 입력, 공개 시험 행동, 동결 기준 예측 |
| `forecast.npz` | 실제 신규 지원과 관측 ID 순서, 획득 점수, 시점별 posterior, 수정·RESET 상태, 모든 arm 예측 |
| `evaluator.npz` | 봉인 TEST 결과, 실제 영향 위치·반사실 원인 metadata |
| `RESULTS.json`, `READBACK_AND_DISPOSITION.json` | 세부 평가, 비용, 원시 lineage와 revision 해시 |

고정 순서 정책의 관측은 world 테이프와 `forecast.npz`의 lane/mode/index 및 환경 개입으로 복구한다. U_M의 RESET은 관측상 동등한 U_W의 계산을 참조한다. 원시 자료와 코드의 무결성은 `SHA256SUMS.txt`에서 확인할 수 있다.
