# ProtoMind v0.10 산출물 읽기와 재현 안내

`ProtoMind_v10_final.zip` 하나를 **새 빈 폴더**에 압축 해제한다. 체크포인트를 포함하므로 Git 저장소만 복제하는 것과 다르다. ZIP의 SHA-256과 파일별 manifest는 함께 제공하는 `ProtoMind_v10_final.manifest.json`, 단계별 Drive 백업 기록은 `docs/v10_backup_receipts.json`, 최종 전달 기록은 `docs/v10_delivery_receipt.json`을 확인한다.

먼저 `docs/TRACK_B_V0_10_REPORT_KO.md`와 실패 원인 분석서 `docs/v10_failure_analysis_KO.md`를 읽는다. 같은 폴더의 두 PNG/SVG 그림(`v10_confirmation_metrics.png`, `v10_growth_curves.png`)과 함께 볼 수 있다. 미경험 관계 조합(Zero-Shot AB) 성공률, AB 직접 학습 이후(Post-AB) 성능과의 구분, 전체 관계 사전 배정(`all_pairs`) 대비 선택적 구조 성장(`growth`)의 비교, 핵심 기능별 제거 실험, 인과적 관계 제거 실험, 부정 대조군 및 제2 행동 쌍(`A2B2`) 검증 결과를 모두 함께 해석한다.

## 포함 자료

- `track_b_v10/`: v0.10 조합적 관계 학습·보존·조건부 적합·다단계 상태-편차 연쇄 롤아웃 코드, 평가기, 프로토콜과 33개 신규 자동 테스트(회귀 포함 총 91개 자동 테스트).
- 이전 `track_b_*`: 변경하지 않은 기반·회귀 구현. 보존 기준 커밋 `51321d01dc84a882352561c51ab424a608645918`은 `research/v0.9-continual-growth` 브랜치 및 `v09_work`에 그대로 보존되어 있다.
- `evidence/v09/checkpoints/model0.pt`~`model4.pt`: 보존 기반 모델 3개(0·1·2)와 새로 학습한 독립 기반 모델 2개(3·4).
- `results/v10_v09_diagnosis.json` 및 `docs/v10_failure_analysis_KO.md`: v0.9 실패 원인 5대 정량 분석 및 10단계 사후 반사실(Counterfactual) 진단 결과.
- `results/v10_pilot/`: 모델 0에서의 15조건 전체 104에피소드 예비 실행, 원시 경험 NPZ, 체크포인트 및 무결성 검증.
- `results/v10_development/`: 모델 0·3에서의 30개 개발 실행(2모델 × 15조건), 원시 경험 NPZ, 별도 관측 NPZ, 최적화 상태를 포함한 체크포인트.
- `results/v10_confirmation/`: 5모델 × 15조건 = 75개 독립 확인 실행, 다중 인스턴스 미경험 조합 탐색(3,600회), 이전 v0.8 목표 회귀 탐색(5,400회), 인과적 관계 제거 및 슬롯 셔플 개입(`added_relation_intervention.json`), 제2 행동 쌍(`A2B2`) 검증, CSV/JSON 분석·원시 경험·체크포인트.
- `docs/v10_confirmation_freeze.json`: 확인 실험 시작 전 코드·모델 해시 동결 기록. `results/v10_tests_complete.xml`: 최종 91개 테스트 통과 기록.

## 재현

로컬 PowerShell CPU에서 `track_b_v10/README.md`와 `track_b_v10/requirements.txt`를 따른다. 기본 실행 환경은 Python 3.13, NumPy 2.5.3, Torch 2.12.1+cpu다. GPU/Colab은 필요하지 않다.

```powershell
python -m tools.v10_verify --out results/v10_confirmation
python -m pytest track_b_v10/tests track_b_v09/tests track_b_v08/tests track_b_v071/tests -q
python -m track_b_v10.experiment --stage confirmation --out results/v10_confirmation_reproduction --workers 8
```

보존 결과 디렉터리를 덮어쓰지 않는다. 실제 중단 후에는 동일 실행 명령에 `--resume`를 붙인다. 체크포인트는 이 연구에서 생성한 신뢰 가능한 파일만 로드한다. 모든 수집 경험과 평가 시드가 있으므로 별도 oracle나 환경 이름을 학습기에 입력할 필요가 없다.

Git 없는 복원 검사와 SHA-256 결과는 `docs/v10_restore_confirmation.json` 및 최종 검증 메타데이터에 기록했다.
