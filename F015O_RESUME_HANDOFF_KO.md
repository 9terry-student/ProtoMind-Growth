# F015-O 인계

- 작업 공간 `C:\Users\Home1\NOUS_F015_TRACK_O\repo` (F014-O 로컬 클론, core.autocrlf=false, gc/maintenance auto 끔; 누락 객체 repack 경고는 무해), 브랜치 `research/nous-jepa-f015-learner-cell` (기준 6120655).
- Core `code/lcn1/`: nkc (G-PR3-1 학습세포 JEPA), ncell (G-PR3-2 신경 세포·수신자), funcs (기능 세포·완화 선택·잠재 세포·긴장 관문), relax (세포 그래프 최소 완화 탐색), inquiry (개입 정체성·가치 인식 탐구), phi (φ-세포·CRP), flm (FLM 명세 v1). 평가 세계 `code/scripts_f015o/worlds_{a,b,c,g1,g2}.py` (EVALUATOR_ONLY).
- 실행: `cd code && PYTHONUTF8=1 python scripts_f015o/runner15.py EXP --workers N --cap S --line L --exp-budget-h H` (EXP = g1, g2, a, b, c, d, ax, g2x, dx; 끝난 작업은 건너뜀). **작업자 × 상한 < 선 잔여** 를 먼저 확인 (D 조기 정지 교훈).
- 분석: `analyze_g1.py`, `analyze_abc.py`, `analyze_g2d.py`, `analyze_ax.py` → `analysis_f015o/`; 판정 `build_verdicts_f015o.py` → `F015O_HYPOTHESES_AND_VERDICTS.json`; P0 `p0_f015o.py` (PASS); 시드 `seed_check_f015o.py`.
- 등록 `registry_f015o/` (권한, 시드 990101–991999 + 등록 예비 988901–988912 / 988921–988930, 예산 선, 계약, gradient 승인, 설계 기록 D-01..D-12, 사전 등록 G1(v1 대체, v2)/G2/A/B/C/D/X, P0, F014-O 실행 매니페스트).
- 원시 결과 `runs_f015o/` (gitignore; Drive 에 zip).
- 다음: 05 문서 §3 F016-O 제안 — 별도 승인 전 시작 금지. Neon Track N 은 읽기 전용.
