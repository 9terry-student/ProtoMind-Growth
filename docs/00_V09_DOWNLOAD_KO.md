# ProtoMind v0.9 산출물 읽기와 재현

`ProtoMind_v09_final.zip` 하나를 **새 빈 폴더**에 압축 해제한다. 체크포인트를 포함하므로 Git 저장소만 복제하는 것과 다르다. ZIP의 SHA-256과 파일별 manifest는 함께 제공하는 `ProtoMind_v09_final.manifest.json`, 단계별 Drive 기록은 `docs/v09_backup_receipts.json`, 최종 전달 기록은 `docs/v09_delivery_receipt.json`을 확인한다. 최종 전달·최종 압축 검증 메타데이터는 압축 이후 작성되어 별도 파일과 Git에도 보존한다.

먼저 `docs/TRACK_B_V0_9_REPORT_KO.md`를 읽는다. 같은 폴더의 두 PNG/SVG 그림과 함께 볼 수 있다. 평균 목표 성공은 개선됐지만 모델별 일관성, 연쇄 조합 실패, 성장 검증 게이트의 부정적 결과도 반드시 함께 해석한다.

## 포함 자료

- `track_b_v09/`: 최종 정책, 수치 전용 학습·계획 코드, 평가기, 프로토콜과 21개 테스트.
- 이전 `track_b_*`: 변경하지 않은 기반·회귀 구현. 기준 커밋 `7d0195de039eae75d9b97f754b19897beeddde7c`는 기존 브랜치에 그대로 있다.
- `evidence/v09/checkpoints/model0.pt`~`model4.pt`: 보존 기반 3개와 새 독립 기반 학습 2개.
- `evidence/v09/bootstrap*_raw.npz`, `models.json`: 새 기반 학습 원시 관측과 출처·해시. `history/ffddada/`에는 실패한 짧은 검증 창 소스를 보존했다.
- `results/v09_pilot_*`: 실패·부분 예비 실행과 최초 전체 10조건. 초기 oracle 실패 격자도 보존했다.
- `results/v09_development/`: 20개 개발 실행, 모든 학습 경험과 별도 관측, 최적화 상태를 포함한 체크포인트.
- `results/v09_confirmation/`: 50개 독립 확인 실행, 7,000목표, 3,600개 이전 목표 회귀 탐색, CSV/JSON 분석·원시 경험·체크포인트. 추가 블록 제거와 고정 홀드 경험 효율은 명시된 사후 진단이다.
- `docs/v09_confirmation_freeze.json`: 확인 전 동결 기록. `results/v09_tests_complete.xml`: 최종 58개 통과 기록.

## 재현

로컬 PowerShell CPU에서 `track_b_v09/README.md`와 `requirements.txt`를 따른다. 기본 실행 환경은 Python 3.13, NumPy 2.5.3, Torch 2.12.1+cpu다. 그림은 독립 환경의 Matplotlib 3.11.2로 생성했다. GPU/Colab은 필요하지 않았다.

```powershell
python -m tools.v09_verify --out results/v09_confirmation
python -m pytest track_b_v09/tests track_b_v08/tests track_b_v071/tests -q
python -m track_b_v09.experiment --stage confirmation --out results/v09_confirmation_reproduction
```

보존 결과 디렉터리를 덮어쓰지 않는다. 실제 중단 후에는 동일 실행 명령에 `--resume`를 붙인다. 체크포인트는 이 연구에서 생성한 신뢰 가능한 파일만 로드한다. 모든 수집 경험과 평가 시드가 있으므로 별도 oracle나 환경 이름을 학습기에 입력할 필요가 없다.

Git 없는 복원 검사와 SHA-256 결과는 `docs/v09_restore_confirmation.json` 및 최종 검증 메타데이터에 기록했다. ZIP 내부 소스·데이터 상태와 압축 후 메타데이터 커밋의 구분은 delivery receipt를 따른다.
