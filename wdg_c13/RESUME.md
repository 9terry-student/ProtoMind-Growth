# WDG-01c13 복구 및 완료 기록

작업트리 `C:/pm-wdg-c13`, 브랜치 `development/wdg-01c13-future-experience`. 사전등록 및 과학 실행 동결 `fbfa6793c1093681a97c55dede57a81b40fa175e`. 패널 중간 게시 `fc4226b49d49a3f74ca8e59b0607945ee5802787`.

Primary 및 Replay에서 latch 12개, irregular 12개, null 8개 전부 완료했다. 원본 실행 디렉터리 `/home/home1/.local/state/wdg-c13-<family>-<primary|replay>-v1`. 각 root의 봉인 SQLite 저널, 상태 JSON과 완료 결과가 있다. Git에도 저널의 원시 레코드를 결과 JSON 안에 보존했다. 복원 지정 root는 `1000503897023`. 기술 실패와 과학 재실행은 0이다.

완료된 패널의 실험 명령은 재호출할 필요가 없다. 아래는 실패한 role만 별도 경로에 재개하는 동결 계약이다. 실행 전 실제 실패 기록을 확인한다.

```powershell
wsl --exec /home/home1/.local/state/wdg-c0-runtime/venv/bin/python -B -m wdg_c13.run --family <family> --output /home/home1/.local/state/wdg-c13-<family>-<role>-v2 --recover-from /home/home1/.local/state/wdg-c13-<family>-<role>-v1
```

패널별 `wdg_c13.analyze <family>`는 검증 후 산출물을 새 경로에만 기록한다. 완료된 산출물 검증에는 `evidence/summary.json`, 패널 영수증 및 `wdg_c13.verify`를 사용한다. SHA-256 매니페스트는 Git 인덱스의 정규화 바이트에서 생성했다. 최종 Git 아카이브와 Drive에서 다시 받은 아카이브를 각각 검사할 수 있다.

```powershell
python -B -m wdg_c13.verify --commit <final-sha> --archive <local-zip> --readback <api-downloaded-zip>
```
