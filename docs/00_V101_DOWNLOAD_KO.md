# ProtoMind v0.10.1 결과와 복원

## 연구 결론

독립 확인5환경×10조건,50실행을 완료했다. 선택적 성장의 관계 정밀도는 발견된 관계 기준100%지만 재현율은11.4%다. 관계가 실제로 필요한 적격 과제9/40(22.5%)에서 모든 조건의 미경험 조합 성공은0이다. 환경 정답에 대한 사전 지식 없는 조합적 일반화가 형성됐다고 주장할 수 없다. 낮은 발견량과 낮은 과제 적격률을 함께 보고한다.

보고서: `TRACK_B_V0_10_1_REPORT_KO.md`. 원시 지표·경험·계획·승인 기록: `results/v101_confirmation/`. 동결·추첨 증거와 백업·복원 영수증은 `docs/v101_*.json`에 있다.

## Drive 다운로드

[기존 연구 폴더](https://drive.google.com/drive/folders/1ZLnm7KLkBXwqF3DUAxvH9EltdDSfcAEw)에 복구, 구현·테스트, 개발, 동결, 확인, 최종 단계별 백업을 보존한다.

최종ZIP은 커넥터의100MiB 한도로 나누어 업로드했다. 다음 파일을 같은 다운로드 디렉터리에 받는다.

1. `ProtoMind_v101_final.parts.json`
2. `ProtoMind_v101_final.zip.part001`
3. `ProtoMind_v101_final.zip.part002`
4. [v101_join.py](https://drive.google.com/file/d/1ySJu9dOgTPnveu7xf2-YfcY1wOCcV6Gu/view)
5. `ProtoMind_v101_final.manifest.json` (ZIP 전체 및 구성 파일 SHA-256)

PowerShell에서 다음을 실행한다. 두 조각과 전체ZIP의SHA-256을 모두 확인하며 기존ZIP을 덮어쓰지 않는다.

```powershell
python ./v101_join.py . final
Expand-Archive -LiteralPath ./ProtoMind_v101_final.zip -DestinationPath ./ProtoMind_v101_restored
Set-Location ./ProtoMind_v101_restored
python -m tools.v101_verify results/v101_confirmation --confirmation
```

체크포인트를 포함한 전체 파일은 ZIP 안에 있다. Git에는 코드·원시NPZ·JSON/CSV·체크포인트 해시를 남기고 .pt는ZIP으로 보존한다. 최종ZIP에는 이전 단계 manifest도 포함된다. ZIP 자신의 manifest와 업로드·복원 후 생성되는 최종 영수증은 별도 파일로 함께 제공한다.

## 재개

```powershell
python -m track_b_v101.experiment --out results/v101_confirmation --seed-file docs/v101_confirmation_seeds.json --workers 2
```

완료된50실행은 건너뛴다. 중단된 실행은16에피소드 간격의 마지막 상태에서 재개한다.112/128시점의 별도 체크포인트도 포함했다. 코드·프로토콜·bootstrap·종자가 다르면 재개를 거절한다. 확인 시드나 정책을 다시 생성하지 않는다.

자동 테스트25개 통과,150개 체크포인트 SHA-256,990개 계획의 물리 재실행, 조건별 경험 일치, fit/hold 분리, oracle 필요성 재계산, growth/all_pairs의 정확한 결과 일치를 검사했다. 확인 체크포인트112→144의 가중치·RNG·평가 결과도 정확히 재현했다. Git 없는 ZIP 추출 디렉터리에서 재검사한다.

이 실험은 대각 전달·단일 축 행동 기저·행동 쌍별 단일 힌지 계열이다. 임의 물리나 임의 비선형 그래프 일반화 검증이 아니다. `branch`는 분기의 한 경로이며 두 목표를 동시에 만족시키는 분기 과제가 아니다. 상세 제한은 `v101_protocol_audit_KO.md`를 확인한다.
