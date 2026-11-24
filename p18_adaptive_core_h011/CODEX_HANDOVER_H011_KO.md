# Codex / 독립 실행자용 H011 검증 및 인계 가이드 (`CODEX_HANDOVER_H011_KO.md`)

- **연구 ID:** `H-P18-H011-ADAPTIVE-CONCEPT-CORE`
- **브랜치:** `research/ag-p18-h011-adaptive-concept-core`
- **작업 공간:** `C:\pm-ag-p18-h011` (`p18_adaptive_core_h011/`)
- **원시 실행 증거 디렉터리:** `C:\pm-h011-evidence\` (`phase1_v1_failed_gate/`, `phase1/`, `phase2/`, `phase3/`, `phase4/`, `phase5/`)
- **동결 실행 지문 (Phase 1 `dev-v2` – Phase 5):** `17386de60bb175c9`
- **독립 검증 상태:** `NOT_INDEPENDENTLY_VERIFIED` (Antigravity가 학습기·세계 생성기·분석을 함께 구현했으므로 독립 검증자 감사 필수)

---

## 1. 독립 감사자가 우선 확인할 7가지 항목

1. **보호 자산 무변경 확인:** `git diff fde24d80338ce6c8d9fb430e63dcc12c720391cc HEAD -- p18_wdg01_h005 p18_wdg01_h006 p18_wdg02_h007 p18_wdg02_h008 p18_wdg02_h009 p18_wdg02_h010 docs` 가 공백인지 확인.
2. **AST 정보 경계 및 계약 테스트 실행:**
   ```powershell
   cd C:\pm-ag-p18-h011
   pytest p18_adaptive_core_h011/test_h011.py p18_wdg02_h010/test_h010.py -v
   ```
3. **시드 비겹침 감사 재확인:** `p18_adaptive_core_h011/evidence/SEED_AUDIT.json` (`144`개 시드 `971101..975308`, 중복 `0`, `771105` 배제).
4. **Phase 1 `v1` 실패 게이트 보존 확인:** `C:\pm-h011-evidence\phase1_v1_failed_gate\` 및 `evidence/PHASE1_V1_FAILED_GATE.json`이 삭제되지 않고 `dev-v2`와 분리 보존됐는지 확인.
5. **5개 단계 동결 지문 일치 및 `EXCHANGE.jsonl` 사전 잠금(10,024건) 검증:** `phase1..phase5/COMPLETE.json`의 `fingerprint` 전원 일치 및 잠금→응답 순서 검사.
6. **통계 재계산 일치 확인:**
   ```powershell
   python -m p18_adaptive_core_h011.analyze --phases phase1 phase2 phase3 phase4 phase5
   ```
7. **Google Drive 클라우드 재다운로드 대조:** `evidence/PUBLICATION_RECEIPT.json`에 기록된 클라우드 파일 ID의 재다운로드 ZIP SHA-256과 내부 `ARCHIVE_SHA256_MANIFEST.json` 전수 일치 확인.
