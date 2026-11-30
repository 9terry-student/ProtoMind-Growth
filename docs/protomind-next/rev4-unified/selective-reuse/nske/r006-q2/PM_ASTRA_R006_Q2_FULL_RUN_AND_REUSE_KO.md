# PM-ASTRA Research 006 Q2 실행 제안과 데이터 재사용

2026-11-30 KST · 승인 전 연구 제안

## 평가 코호트와 재사용

1. **동결 Q1 보관 자료에서의 Q2 후속 비교.** Q1 분석 원장의 64환경과 원시 ZIP의 환경 ID, 런타임 분기, `store.npz`/sidecar, ledger masked query, 봉인 후 GL256 평가 행을 원본 경로·SHA로 묶는다. TEST query ID와 평가 행을 결합해서 고정 (m(h))를 재사용한다. 정식 비교는 Q2 개입 산출물의 새 경로에 기록한다. 이 코호트의 출처 표기는 `Q1_REUSE_FOLLOWUP`이며 DEV 설계와 Q1 관찰 이력을 명시한다.
2. **P 공유의 사전 수치 점검.** 4개 Q1 런타임 보관 분기와 W1/W2를 대표하는 최소 승인 부분표본을 미리 배정한다. 이미 보관된 P 수준과, 같은 마스킹 prefix·가중치·지원으로 R/X/C/D와 함께 계산한 P의 쌍을 비교한다. 각 G와 family에서 API 조합별 GL32 수준과 공통 P `ω`의 위험 이동, K2 활성·promote 및 canonical 반올림 진단을 저장한다. 현재 DEV의 2개 런타임 비교는 방법의 작동 증거다. Q1 혼합 사용 자격은 별도 평가 대상이다.
3. **P 선택 기준.** 같은 런타임 P를 기본으로 둔다. 보관 P를 쓸 때는 승인 부분표본에서 G별 절대 위험 이동이 6.25e−5 미만이고 P 기반 가중치와 해석상 결정 경계가 안정적이어야 한다. 노드 차이 1e−8 초과는 원인과 위험 차이를 함께 조사한다. 필요하면 동일 환경의 전 조건을 같은 worker 또는 동질 런타임에서 처리한다. 저장 hash와 결과를 잠그고 계산 중 런타임 세부 환경은 기록한다.
4. **독립 평가.** Q1 재사용에서 관찰된 효과와 분산은 새 연구 계약의 환경 수와 비용 계획에만 활용한다. 새 환경의 배정·접근은 별도 승인과 사전 동결 뒤에 진행한다. 기존 개발 4환경은 확증 표본에서 제외한다. donor bank는 비교 환경과 분리하고 family·G·체크포인트·작동 부호별 미리 고정한다. 독립 환경마다 같은 bank에 조건부로 동일 배정을 사용한다.

Q1의 모델 가중치 8개, BL1 등 기준군, evaluator (m(h))와 SHA, 기존 P의 ledger hash, 분석 결과와 실패 이력은 출처 연결에 쓰인다. Q1 P store에는 실제 부모 계수가 없으므로 X/C/D에 필요한 부모는 봉인된 지원만으로 구성한다. 지원 원시 배열이 없다면 별도 승인 범위에서 동결 RNG의 동일 키 재구성이나 과거 입력의 검증 가능한 회수를 선택한다. 현재 조사는 기존 DEV의 보관 S/Q만 사용했다. Q1 공식 모델·세계·선택기 경로의 전체 재실행은 필요 없다. Q3와 OMEGA 통합은 후속 계약 대상이다.

## 보강 비교

- **부모 내용과 가용성.** Xsame 및 Xcross의 K2 활성 mask, normalized operator 크기, 게이지 동치와 환경 부호를 함께 기록한다. donor가 활성을 바꾸면 원래 효과를 유지하면서 활성 mask 일치 진단을 별도로 낸다.
- **D의 경계 민감도.** 현재 D는 동일 원시 전이와 순서를 한 trace로 fit한다. 다음 비교에 에피소드마다 K1 GRU와 K2 HMM만 초기화하고 회귀 증거를 공통 적합하는 단일 직접 대조를 사전 지정한다. 계산 순서와 가상점 수의 효과도 검토한다. P가 R과 Xsame에서 이겨도 D의 위험·비용과 경계 민감도가 남아 있으면 재귀 경로의 독립 우위를 좁혀 해석한다.
- **통계.** 계약의 공통 가중치와 G별 10개 우선 비교, 환경 단위 Holm, 동일 family 가중 및 0.000625 실용 기준을 적용한다. 효과 분포, 군집과 donor 동률 여부, 후보별 수준, T별 함수, C−R 위해를 보존한다. NSKE 유보는 별도 보조 결과다. W1/W2 효과 방향과 비용을 각각 보고한다.

## 실행·재개와 비용 제어

Forecast, 오프라인 채점, 감사, 패키지 생성을 따로 실행한다. 전체 manifest 검증은 실행 입력을 준비할 때 한 번 하고 세션마다 작은 source/checkpoint ID만 확인한다. 환경의 모든 조건을 한 런타임에 배정해 계산하고, Kaggle과 Colab에는 중복 없는 환경 shard를 배정한다. 입력 checkpoint와 공통 donor 텐서는 worker당 재사용 가능하다. DEV는 원자 교체된 환경 NPZ와 별도 계측 JSON으로 재개하며, 후속 대형 실행에서는 동일 구조를 환경×모델 하위 파일까지 적용하고 검증 후 최종 환경 marker를 한 번 발행한다. 중단 중 파일은 완료 산출물과 독립 경로로 남긴다.

이 단계의 DEV에서 별도 기록한 적응·32개 노드·쓰기·GL256·감사 CPU와 wall을 예산식의 입력으로 사용한다. 공식 TEST 64프로브에 필요한 node 비용을 우선 산정하고 NSKE 추가 진단을 별도 비용으로 청구한다. Q1 evaluator 행 재사용 시 GL256, 순차 UPDATE 실행 및 서명 원장을 다시 계산하는 비용이 빠진다. 승인 전에 Kaggle/Colab 할당·배치 효과와 I/O를 소수 짝에서 실제 측정해 Q2 예산을 좁힌다. 약 36 CPU-h라는 Phase F 숫자의 검토 및 본 DEV 기반 산술 외삽은 개발 보고서에 있다.

## DEV 실행과 산출물

동결 패키지 `SRPD_EXECUTION_PACKAGE_V3`, R41 DEV ZIP 및 선택적인 TAU CROSS DEV 디렉터리를 확보한다. 예시에서 `PACKAGE`, `R41_ZIP`, `TAU_DIR`는 그 절대 경로다. Windows의 비 UTF-8 로캘에서는 `-X utf8`로 동결 평가자의 소스를 읽는다.

```sh
python -X utf8 q2_dev.py --package PACKAGE prepare --archive R41_ZIP --inputs fixtures
python -X utf8 q2_dev.py --package PACKAGE predict --inputs fixtures --out raw/windows --stop-after 1
python -X utf8 q2_dev.py --package PACKAGE predict --inputs fixtures --out raw/windows
python -X utf8 q2_dev.py --package PACKAGE predict --inputs fixtures --out raw/wsl --profile p --envs W1_276001 W2_276001
python -X utf8 q2_dev.py --package PACKAGE evaluate --archive R41_ZIP --reference TAU_DIR --out raw/windows
python -X utf8 q2_verify.py --windows raw/windows --wsl raw/wsl --out raw/Q2_READBACK.json
python -X utf8 -m unittest -v test_q2_dev
```

명령 4는 두 번째 CPU 런타임의 같은 fixture로 실행한다. `--envs`는 관측 DEV allow-list의 일부를 한 번에 처리한다. forecast NPZ의 `meta`에는 provenance와 소요시간, donor lane 및 lineage가 있고 array에는 마스킹 S/Q·운영 부모·후속 상태·node 수준을 담는다. evaluator JSON에는 GL256, 위험 분자와 분모, 대비, 부호/T별 진단, UPDATE 유보, 수치와 비용이 있다. `Q2_READBACK.json`에서 별도 배열 수준 대조를 확인할 수 있다. [Q1 원장과 zip 목록](../srpd-v3-mixed-analysis/SRPD_V3_MIXED_FINAL_REPORT_KO.md)
