# P18 H008 운영 및 거버넌스 감사 (`governance_readback`)

- **연구 ID:** `H-P18-H008-FUNCTIONAL-CONCEPT-AND-REVISION`
- **과학적 상태:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`
- **독립 검증 상태:** `NOT_INDEPENDENTLY_VERIFIED`
- **격리 작업공간:** `C:\pm-ag-p18-h008`
- **독립 연구 브랜치:** `research/ag-p18-h008-functional-concept-revision`
- **기준 H007 HEAD:** `a069df9a56cafb90bb9384846bf35af66040b21d` (`origin/research/ag-p18-h007-structural-growth` 일치 확인)
- **보호 H006 HEAD:** `2662389eafcde5c5d650474c12d366875dfa49a9`
- **보호 H005 HEAD:** `ad380f25d538ad70d794422c704ad75c1a99b83d`

## Governance Readback

1. **실제 확인 문서 해시:**
   - `AGENTS.md`: 읽음 (작업 규율, 격리 브랜치, 무과장 보고, 보호 자산 불변 준수)
   - `docs/RESEARCH_CONSTITUTION.md` (P01–P18 전문): Git blob `a7bdb81f1e0545e06e9e5dce5d4c30ec0beb28bd`
   - `docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md`: 읽음
   - `docs/governance/` 전체 (P18 MANDATE, Track B, AI-Edison 등 12개 파일, `WDG-GOV-2026-11-23-v1`): Git tree `b7f4ad5d9062a63ac9529602483dc1b18cb7738e`
   - H007 문서·코드·결과 전체 (`H007_DEV_REPORT_KO.md`, `H007_PROTOCOL.json`, `PRIOR_AND_LEAKAGE_AUDIT.md`, `H006_INDEPENDENT_AUDIT_CORRECTIONS_KO.md`, `NEXT_PREREG_DRAFT_KO.md`, `core.py`, `world.py`, `evaluator.py`, `rivals.py`, `study.py`, `WORLD_METRICS.csv`, `STRUCTURE_CAUSAL_ABLATIONS.json` 등): 읽음 및 Phase 0 감사 완료
2. **보호 자산 불변 선언:**
   - 공식 E0 (`ag-1acbffce20092ea8`, `SCIENTIFIC_HOLD`, rev 23): 미변경
   - Continuous CPU (`WAIT_RESOURCE`, rev 194): 미변경
   - 미확정 Director INTENT 및 동결 확증 시드·원장·체크포인트: 미변경
   - H001–H007 코드·결과·원장: 미변경
3. **자원 및 실행 안전 수칙:**
   - 16 CPU 코어 중 최대 8워커, 워커당 `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`.
   - Phase 0 → Phase 1 → Phase 2 → Phase 3 → Phase 4 단계별 실행 및 매 단계 원시 영수증(`RUN.json`, `COMPLETED.json`) 보존.
   - 실패·반례·강한 기준선 승리 사례 삭제 금지.
