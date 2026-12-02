# P1ST-002 연구 계획 (`RESEARCH_PLAN`)

- **연구 ID**: `P1ST-002` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-002`) — Independent Fundamental Research and Architecture Reconsideration
- **브랜치**: `research/nous-jepa-phase1-single-tool-002` (분기점 `234d1f5`, P1ST-001 자산 불변)
- **성격**: 단일 스칼라 기초도구를 이해·학습하는 JEPA 계열 모델의 독립 기초 연구. CO-JEPA/DEH 계승 의무 없음.
- **권한 경계**: 비경사 연구·구현·검증 허용. 신규 gradient 실행은 사용자 별도 승인 전 금지(`G-MIXDOG-06` 잠금 제안). `G-MIXDOG-01–05` 경계 유지, `G-MIXDOG-05` 재실행·잔여 예산 승계 금지. 유료 API·GPU 0.
- **자원 예산(자체 등록, 비경사)**: 총 `2.0 CPU-h` 상한(단일 스레드 BLAS), GPU `0`, 유료 API `0`. 초과 우려 시 중단 후 보고.

## 단계
1. 기존 자산·권한 상태 확인 — 완료
2. 실패 원인 귀속 포렌식 F01–F04 (비보고 시드 `2200101–2200136`) — 완료 (`docs/01`)
3. 근본 수학(정의·정리·반례·미해결 문제) — `docs/02`, 독립 적대적 수학 검토
4. 경쟁 방향 결정 — LC-JEPA 채택 (`docs/01` 4절)
5. 구현 — `core/lc_jepa.py`; 평가 하네스·신규 세계(SOW-5 결합 비공액, SOW-6 가환) `eval/`
6. 개발 튜닝(비보고 `2200181–2200188`) → 사전등록 동결(`docs/03`, 동결 커밋 `ebd622b`) → 동결 커밋에서 비보고 스모크 `2200225` — 완료
7. DEV 24-루트(`2200201–2200224`) 1회 실행·판정 — 완료(7/9 SUPPORTED)
8. 독립 코드 감사(사전·사후) — 완료(동결 전 3차 PASS, 사후 PASS)
9. `G-MIXDOG-06` 잠금 제안서(`docs/05`) — 목적함수 감사 PASS, 실행 계약 미완, 실행은 승인 후
10. 한국어 종합 보고서, 기록부, GitHub·Drive·ZIP·SHA256 보존 및 원격 검증 — `docs/04`, 보존 진행
