# Track B World Discovery governance_readback

2026-11-23 KST · 독립 개발 작업 시작 감사.

| 항목 | 검증 결과 |
| --- | --- |
| repo_root | `C:\pm-ag-blind-v1010`은 실제 Windows Track B 작업트리다. 현재 ChatGPT 프로젝트 상위 디렉터리와 Desktop의 동명 디렉터리는 Git 저장소가 아니다. v0.10.9 작업트리는 `C:\pm-ag-blind-v109`다. |
| track / branch_head | `research/ag-blind-compositional-v1010` 로컬/원격 `e21fa5bb02816df5dd2ea6eb4d9927078783ddac`, Git 트리 `1550acf6f09f6395826b536e853f7f4fe0e87a57`. v0.10.9 `22badeb440d9a3430ab310ff671a2b32ad19a4d4`. |
| charter_sha_or_commit | 기준의 `docs/RESEARCH_CONSTITUTION.md` P01–P18 전문과 `docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md`를 읽었다. 두 파일의 바이트 SHA-256은 `2552c63c30867a5ed0f13536072856b6019205f78c318618a581e76a9472a1ed`로 같다. |
| 문헌 | `docs/TRACK_B_ORIGIN_RESEARCH_PROGRAM.md`, `docs/RESEARCH_DECISIONS_AND_OPEN_QUESTIONS.md`, `docs/TRACK_B_EVIDENCE_LEDGER.md`, v0.10.9/10 보고서, 각 실험 원장과 동결/시드 파일을 대조했다. 기존 지식 주입 금지, 새 경험의 출처, 거짓 관계의 실제 사용과 손실, 개발·확인 구분을 적용한다. |
| governance_version | `WDG-GOV-2026-11-23-v1`. 진입점 `AGENTS.md`, `docs/governance/README.md`, 00–07, `tracks/TRACK_B_MANDATE.md`를 별도 문서 커밋 `8b8e159245a61c5fe588f4a3f4d1e24220c35b5e`에서 검토했다. GitHub 비교에서 v0.10.10 HEAD보다 1 커밋 앞섰고 차이는 문서 13개 추가였다. 해당 head의 열린/닫힌/병합 PR은 조회되지 않았다. 기존 Track B 브랜치에는 미병합이었다. 이 연구용 새 브랜치가 문서 커밋을 상속한다. 기존 작업트리와 원격 기준 브랜치는 이동하지 않았다. |
| research_state | v0.10.9는 독립 환경 64개로 완료했다. H3/H5는 부분 지지이며 H5 Post ABC 비열등성은 미결이다. v0.10.10은 `DEVELOPMENT_PRESERVED_INDEPENDENT_CONFIRMATION_HELD`, 확인 계약 `DRAFT_NOT_FROZEN`, 시드 `NOT_DRAWN`, 등록 0개, 공식 실행 0회다. 확인 적격 표본, 검정력, 드물게 나타나는 실제 피해율과 CPU 매칭이 미결이다. |
| 미완료 작업 | v0.10.10의 Git status에는 확인 설계 폴더, 검정력 산정, 미완료 계약 게이트·기전 진단·계산 보정 7개 도구가 미추적 경로로 있었다. 기준 작업트리를 건드리지 않고 보존했다. v0.10.9에는 변경이 없었다. |
| 실행·CPU 리스 | Windows 프로세스 및 실행 중 WSL 배포판을 조회했다. 해당 연구 워커는 발견되지 않았다. SQLite를 읽기 전용으로 조회한 `C:\research-resource-broker\ledger\leases.sqlite`과 `C:\pm-ag-workspace\broker\ledger\leases.sqlite`의 CPU 리스는 각각 16개·315개가 모두 RELEASED였다. 기존 리스에는 쓰지 않았다. 로컬 개발 실행은 새 Windows 프로세스와 논리 CPU 1개를 사용했다. |
| 별도 트랙 | AI-Edison 상태·daemon의 E0 계약 `SCIENTIFIC_HOLD`, 프로그램의 `PROGRAM_WAIT_RESOURCE`를 읽었다. 로컬 슬롯 90개 중 산출물/실패 파일이 없는 intent 1개를 관찰했다. 그 작업의 원격 실행 결과는 확정하지 않았다. 별도의 P18 M1d 로컬 보고서는 `SCIENTIFIC_HOLD`다. 두 트랙의 브랜치·원장·작업·CPU 리스는 읽기 경계 안에 두었다. |
| next_falsifiable_question | 동일 학습기, 72회 관측과 동일 자원 상한에서 질문을 제거하거나 일반 능동 탐색을 사용하면 미경험 개입 예측과 후속 학습이 약해지는가? |
| core_vs_external_origin | Core가 형성한 수치 경쟁 예측, 질문, 행동과 수정은 Core의 경험 산출물이다. 센서, 절차, 환경, 평가, 아키텍처는 외부 설계다. |

## 보호 자산과 해시

| 자산 | 검증한 고정값 |
| --- | --- |
| v0.10.9 동결 코드 | 원장에 기록된 SHA-256 `d32cb29a34c2b0d6ef2037716b95c694f09bdc7f46de39e744965509001dd650`. 동결 코드의 재실행은 하지 않았다. |
| v0.10.9 동결 계약 | `a3a21fbf0779fb6429db6f1f43152bf03912b1306ce86970a8ec86502fecf597` |
| v0.10.9 보호 시드 레지스트리 | `594dc9bdccaebd8dad68b2c734e129c3588316c318c591220f791a64e0029f68`. 전체 64개, 16개 확장 식별은 전체와 중첩되는 기록이다. 값은 보고서에 반출하지 않았다. |
| v0.10.9 원시자료·체크포인트 | 기준 Git 경로 `results/v109_confirmation/`, 로컬에서 manifest SHA-256 `08b3f82a5d818490fce209adb7897e5126c99ad9cd076bea75e3b1ab1fa33163`. 전체 원본은 기존 Drive 보관소에 있다. |
| v0.10.10 개발 코드와 미동결 계약 | 초안의 개발 코드 SHA-256 21개 기술 항목을 현재 바이트와 대조해 모두 일치했다. 초안 SHA-256 `3544d56b11e9e0d81ec6476016bf39dd311f4172f112b0514d8bc120263ac6b4`. 공식 확인 코드 해시 계약은 없다. |
| v0.10.10 보호 레지스트리와 중단 복구 | 미추첨 레지스트리 SHA-256 `2a8d74c7148383ee767e80e5602d00ca85652a19e4e29e2d33c35b75f7e51ae2`. 기존 자체 시드, 원시·실패 자료와 복구 커밋 `0249f308`, `results/v1010_development/` archive manifest SHA-256 `0294d3de07f7443f16c74e6873af3405bba0c487a6d165a245db7ca0de568a87`. |

기존 개발 파일럿 `cbd4f4a3e7261823b68bfaac6237df962f7c057a`와 보관소를 읽어 진전 기반 정책에서 질문 제거가 더 낮은 Brier를 보였음을 확인했다. 이 기록은 경쟁 증거로 참고했으며 시드·학습 상태·관측 원본을 가져오지 않았다. [기존 파일럿](https://drive.google.com/drive/folders/1wgxS5G0Qz3H97cv5p1GLHFueZh-ANhpo) · [v0.10.9 보관소](https://drive.google.com/drive/folders/1ncjx_yvJ3em7EfSCtTzWVPdEdE3PWxjw) · [v0.10.10 보관소](https://drive.google.com/drive/folders/1HWAePZe2Gqmh82JEJgjXT95vzgTr9M7e)
