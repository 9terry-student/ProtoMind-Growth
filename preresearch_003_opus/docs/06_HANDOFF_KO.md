# PR003-06 — 인계

- 작업 공간: `C:\Users\Home1\NOUS_ARCH_PRE003_OPUS\repo` (R013 저장소 로컬 클론), 브랜치 `research/nous-jepa-architecture-preresearch-003-opus` (기준 R013 ca06284). 모든 산출물은 `preresearch_003_opus/` 아래.
- 문서 `docs/00–06` (KO). 상태 `registry/PR003_EXECUTION_STATE.json`, 설계 기록 `registry/PR003_DESIGN_LOG.json` (D-PR3-01..04), 사전 명세 `registry/PROTOTYPE_PRESPECIFICATION_PR003.json`, 시드 `registry/SEED_ALLOCATION_PR003.json` (987001–987999, 충돌 PASS), gradient 등록 `registry/GRADIENT_PATH_REGISTRATION_PR003.json` (미승인·미실행).
- 코드 `code/lcn/cells.py` (Core: 세포 신념·계보 융합·긴장 e-과정·맥락 공변 BF·닫힌형 잠재; 세계를 import 하지 않음), 프로토타입 `code/proto_p1_joint.py`, `proto_p2_contam.py`, `proto_p345.py`, 분석 `code/analyze_pr003.py`, 계량기 `code/meter_pr003.py` (Job Object, 4 CPU-h 상한). R013 의 `code/rkl3/algebra.py` 와 `code/scripts_r013/worlds13.py` 를 읽기 전용으로 재사용.
- 결과 `results/` (원시 JSON, 분석, 요약, CPU 원장 0.155 CPU-h).
- 재현: `cd preresearch_003_opus/code && python meter_pr003.py P1 2400 -- python proto_p1_joint.py ../results/P1_joint.json` (P2, P345, P5v2 동일), `python analyze_pr003.py`.
- Neon 의 작업 공간·브랜치는 읽기만 했다 (git fetch 로 커밋 41b6f69 의 문서 열람).
- 다음: R014 재설계안 NOUS-LCN-0 (05 문서 §2) — 별도 승인 전 시작 금지.
