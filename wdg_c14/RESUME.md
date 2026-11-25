# WDG-01c14 보존 및 복구

작업트리 `C:/pm-wdg-c14`. 브랜치 `development/wdg-01c14-experience-relations`. 사전등록·과학 실행 동결 `4c458471e93222687a704c2f4a66fb7e1885bb2e`. 패널 중간 보존 `41ac407d76dfc040ccbc7ea1e92e80b43256d46b`.

원시 디렉터리 `/home/home1/.local/state/wdg-c14-<family>-<role>-v1`. 패널은 affine 12, saturation 12, interaction_null 8, 역할은 primary와 replay다. 모든 실행 완료. 실패·재실행 0건. 지정 복원 root `119170569576588`. 저널은 SQLite 원본과 Git의 압축 결과에 보존됐다.

새로운 출력 경로로 실패·누락 root만 복구하려면 아래 계약을 사용한다. 기존 role의 정상 완료에 대한 추가 과학 실행을 하지 않는다.

```powershell
wsl --exec /home/home1/.local/state/wdg-c0-runtime/venv/bin/python -B -m wdg_c14.run --family <family> --output /home/home1/.local/state/wdg-c14-<family>-<role>-v2 --recover-from /home/home1/.local/state/wdg-c14-<family>-<role>-v1
```

`wdg_c14.analyze <family> [v2]`는 해당 역할의 기술 실패 원본과 후속 결과를 구분한다. `summary`는 집계 및 사전 문턱에 따른 판정을 기록한다. 완료된 산출물은 새 파일만 쓰는 도구이므로 게시본의 검증에는 다음 명령을 사용한다.

```powershell
python -B -m wdg_c14.verify --commit <final-sha> --archive <local-zip> --readback <api-downloaded-zip>
```
