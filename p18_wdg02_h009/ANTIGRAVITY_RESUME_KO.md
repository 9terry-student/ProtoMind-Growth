# Antigravity 복귀 인계

- 작업 공간 `C:/pm-ag-p18-h009`, 원래 Antigravity 작업트리. 브랜치는 `research/ag-p18-h009-compositional-discovery`, H008 기준 커밋은 `9cc08291b98f639517d3bccc79e781389b389146`이다.
- 인계 당시 H009 파일은 로컬 미추적 상태였으며 원격 ref가 없었다. 실행 작업 0, 마지막 자동 테스트 24 통과·1 실패였다. 원본은 `C:/pm-h009-codex-evidence/ANTIGRAVITY_PRE_EDIT.zip`에 보존했다. SHA-256은 `d6e99adcc851af2847f6a76e1743e8a782f7d475a19a7a8969dce997f8b7054b`이다.
- 단일 부모의 상태 변조 후보 누락을 복구했다. 대조군 사이 같은 메뉴 응답을 고정하고, 보조 세계 중복을 제거했다. 잠금·원시 응답·목표 궤적·checkpoint·세계 완료 영수증을 보존했다. 자세한 차이는 `CODEX_RECOVERY_AMENDMENT_KO.md`에 있다.
- 최종 H005–H009 테스트 25/25 통과. H009 Phase 1–4 28/24/22/16, 90세계, 2,840 결과행 완료. 완료된 세계·비교군의 정확한 목록은 ZIP 내부 각 `COMPLETE.json` 및 영수증에 있다. 이 세계와 비교군을 새로 실행하지 않는다.
- 현재 H009 실행 중인 워커와 남은 개발 셀이 없다. 공식 E0·CPU 경로는 건드리지 않았으며 미확정 제출 재시도도 수행하지 않았다.
- `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`, `NOT_INDEPENDENTLY_VERIFIED`. 핵심 반례는 C·D의 리플레이 신경망 MSE 우위, 합성 노드의 재귀적 재사용 불가, 함정에서 실패 기억의 부정 효과다.
- 즉시 이어서 할 작업은 H009 개발 증거를 별도 검토자로 감사하는 것이다. 원시 경로가 있는 Windows 작업트리에서 `$env:PYTHONPATH = (Get-Location).Path` 후 `python p18_wdg02_h009/evidence/verify.py C:/pm-h009-codex-evidence/dev-v2 p18_wdg02_h009`를 사용한다. 통계 재구성 명령은 `python p18_wdg02_h009/evidence/analyze.py C:/pm-h009-codex-evidence/dev-v2 p18_wdg02_h009`이다. 둘 다 월드 학습을 실행하지 않는다.
- 최종 연구 커밋과 Drive 보존 및 SHA-256은 `evidence/PUBLICATION_RECEIPT.json`에서 확인한다. 이어갈 실제 반증 계약은 `NEXT_PREREG_DRAFT_KO.md`이며 아직 미동결이다. H010이나 공식 확증 경로를 시작하지 않는다.

## 보존 검증

- 연구 데이터 커밋은 `c3dd5d5c1b2148b9312338e34caabd151d572f09`이다. 원격에서 다시 가져온 Git 객체와 로컬 파일 및 Drive ZIP의 코드·보고·지표 37개가 모두 SHA-256으로 일치했다. 이 문서와 검증 영수증의 후속 커밋은 같은 브랜치에서 `git ls-remote origin refs/heads/research/ag-p18-h009-compositional-discovery`로 확인한다.
- Drive 파일 ID는 `1y48AUyvfMZxYxVgeMiYhehkzQnyjKdwb`이다. 인증된 원격 재다운로드와 Drive 마운트에서 41,335,516바이트의 SHA-256 `aa6fe3af7fa63d2108920e5b898b1237b2723bdea85e2583154c39a191e710cf`을 확인하고 원격 ZIP 내부 410개 파일을 전수 검증했다. [H009 개발 증거 ZIP](https://drive.google.com/file/d/1y48AUyvfMZxYxVgeMiYhehkzQnyjKdwb/view?usp=drivesdk)
