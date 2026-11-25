# WDG-01c15 실행 및 복구 위치

작업트리 `C:/pm-wdg-c15`. 개발 브랜치 `development/wdg-01c15-selective-revision`. 동결 `346ce9d87dffe4653666c40034d240a21d1abcf2`. 패널 중간 게시 `a6b025889bd7ecae627129256d38b077a61f48fa`.

원시 역할 디렉터리는 `/home/home1/.local/state/wdg-c15-<family>-<role>-v1`. 계열 `stable`, `local_contact`, `primitive_change`, `hidden_contact`; 역할 `primary`, `replay`. 각 8개 root 전부 완료했다. 신규 실패 및 재실행 0건. 지정 복원 root `1571492690403`. 봉인 SQLite 저널을 원시 디렉터리에, 원시 봉인 레코드 및 상태를 Git과 Drive 증거 ZIP에 보존했다.

아래 명령은 보고된 실패 또는 누락 root를 새 경로에 재개하는 계약이다. 완료한 role은 재실행할 필요가 없다.

```powershell
wsl --exec /home/home1/.local/state/wdg-c0-runtime/venv/bin/python -B -m wdg_c15.run --family <family> --output /home/home1/.local/state/wdg-c15-<family>-<role>-v2 --recover-from /home/home1/.local/state/wdg-c15-<family>-<role>-v1
```

`wdg_c15.analyze <family> [v2]`는 실패와 완료본을 구별하며 `summary`는 사전 기준을 적용한다. 완료 산출물은 검증기로 대조한다.

```powershell
python -B -m wdg_c15.verify --commit <final-sha> --archive <local-zip> --readback <api-downloaded-zip>
```
