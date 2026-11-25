# WDG-01c16 실행 위치와 복구 계약

작업트리 `C:/pm-wdg-c16`. 개발 브랜치 `development/wdg-01c16-sensory-transfer`. 과학 실행 동결 `8d19fc3d857f361c55e4e399029f04d785c53955`. 패널 중간 보존 `22b62252ffb4d9c1dc5efd16c9d6fa238532645d`.

원시 역할 디렉터리 `/home/home1/.local/state/wdg-c16-<family>-<role>-v1`. 계열 `shared_same`, `shared_sensor`, `changed_same`, `changed_sensor`, `aliased`. 역할 `primary`, `replay`. 각 계열 8쌍 완료. 기술 실패 및 재실행 0건. 별도 실제 복원 지정 root `73260499276229`. SQLite 봉인 기록과 원천 및 최종 상태는 역할 디렉터리에 있고 Git 및 Drive에는 압축 증거가 있다.

실패·누락 쌍만 새 출력 경로에 재개할 때 사용할 동결 명령이다. 완료한 쌍에 대해 다시 실행할 필요가 없다.

```powershell
wsl --exec /home/home1/.local/state/wdg-c0-runtime/venv/bin/python -B -m wdg_c16.run --family <family> --output /home/home1/.local/state/wdg-c16-<family>-<role>-v2 --recover-from /home/home1/.local/state/wdg-c16-<family>-<role>-v1
```

`wdg_c16.analyze <family> [v2]`는 기술 실패 원본과 재개 결과를 별도로 보존한다. `summary`는 동결 기준으로 집계한다. 완료 산출물 검증은 새 실행 없이 수행한다.

```powershell
python -B -m wdg_c16.verify --commit <final-sha> --archive <local-zip> --readback <api-downloaded-zip>
```
