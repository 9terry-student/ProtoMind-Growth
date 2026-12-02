# NOUS-JEPA — MIXDOG UNIFIED 001: 연구 인계 문서 (RESUME HANDOFF)

- **현재 상태**: `G_MIXDOG_01_CLOSED_G_MIXDOG_02_FROZEN_PRE_AUDITED_AWAITING_APPROVAL` (`G-MIXDOG-01` 위반 기록 보존 종결 완료; `G-MIXDOG-02` 0-gradient 사전 구현·3차 독립 사전 감사 **`APPROVE`**·동결 스냅샷 완료; 실제 gradient 실행 승인 대기)
- **로컬 독립 작업 공간**: `C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo`
- **Git 브랜치**: `research/nous-jepa-mixdog-unified-001` (기준 `a328e58`, 비경사 스냅샷 `2be813b94a852040c6a647cf82c345359f848477`, G-01 최종 스냅샷 `46ecb36949a5f62911314a07e2b309c9c65bc210`)
- **Drive 동기화 폴더**: `G:\내 드라이브\Claude outputs\MIXDOG\UNIFIED_FOUNDATIONAL_RESEARCH_001\` (공식 루트 ID `1sw7zjAhl20UvIJ8Bs4uDtTaSG2pQish6`)

## 1. 재개 시 즉시 확인 명령 (0 gradient steps)
```powershell
cd C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo
python -B mixdog_unified_001/experiments/run_p0_boundary_check.py
python -B mixdog_unified_001/experiments/run_g_mixdog_02.py --dry-run-contract
python -B -m unittest discover -s mixdog_unified_001/tests -p "test_*.py" -v
```

## 2. 보존된 기준 스냅샷 및 현재 상태
- **비경사 기준 스냅샷 (`2be813b`, Drive `NOUS_OPERA_UFR001_NONGRAD_BASELINE.zip`, 불변 보존)**: P0 PASS, 15/15 테스트 OK, 11/12 SUPPORTED + `H-M1-3` NOT_SUPPORTED (Study M1 적용 범위 명시 완료: 고정 미지 $r=3$ 부분공간 $V \subset \mathbb{R}^{16}$ 및 연구자 제공 `tanh(x1*x2)` 후보 검증).
- **`G-MIXDOG-01` 종결 스냅샷 (`46ecb36`, Drive `NOUS_OPERA_UFR001_NEURAL_FINAL.zip`, 불변 보존)**: 누적 스텝 `350,400 / 96,000` 위반 기록·`0.3124 / 2.5 CPU-h`·독립 감사 `REJECT`·원시 `RUN1..4` 결과 및 12 체크포인트 전량 보존, `CLOSED_DO_NOT_EXECUTE` 영구 잠금.
- **`G-MIXDOG-02` 동결 사전 준비 (`docs/07`, `docs/08`, `records/INDEPENDENT_PRE_AUDIT_G_MIXDOG_02.md`)**:
  - `core/gradient_ledger.py`, `core/neural_opera_g2.py`, `eval/neural_worlds_g2.py`, `experiments/run_g_mixdog_02.py`, `tests/test_g_mixdog_02_contract.py` 구현 완료.
  - P0 `PASS` (23 파일 0 위반, 8 시드 범위 충돌 0), `--dry-run-contract PASS` (`smoke_seed=996037`, `out_rms_rel_diff=1.78e-16`), 단위 테스트 `31/31 OK`, 실제 gradient **`0 steps`**, 실제 원장 미생성.
  - 3차 독립 적대적 사전 감사(`review-pre-g02`): 1차 `REJECT` → 2차 `CONDITIONAL_APPROVE` → 3차 최종 **`APPROVE` (P1 0건, P2 0건)**.

## 3. 다음 세션 행동 (사용자 별도 승인 필요)
1. **사용자 승인 시 실행 절차 (`docs/08_G_MIXDOG_02_EXECUTION_PROPOSAL_KO.md`)**:
   - `records/GRADIENT_REGISTRATION.json`의 `G-MIXDOG-02` `approval_state`를 `APPROVED`로 변경.
   - `python -B mixdog_unified_001/experiments/run_g_mixdog_02.py --smoke` 실행(`smoke_seed=996037`, 2,400 steps) → 실측 `cpu_h * 3 < 0.03` 및 `all_ownership_zero == True` 확인.
   - `python -B mixdog_unified_001/experiments/run_g_mixdog_02.py` 단일 동결 본실행(24루트 `996013–996036`, 총 상한 `182,400` steps / `0.80 CPU-h`).
   - 종료 후 24개 루트 JSON과 원장 24개 `COMMIT` 대조 → 독립 사후 감사 → GitHub + Drive 이중 보존.
2. **금지 사항 유지**: 보호 시드 사용 금지, `G-MIXDOG-01` 재실행 금지, `main`/선행 브랜치/기존 스냅샷 ZIP 덮어쓰기 금지, 사용자 승인 전 `G-MIXDOG-02` gradient `0 steps` 유지.
