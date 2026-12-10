# FKC-044 Resume & Handoff Guide

- **Current Phase:** `FKC-044` (`protomind_core` **v1.8.0**) — confirmatory run complete and verified on branch `research/protomind-fkc-044-construction-revision-interaction`. Preservation state: `EXECUTION_STATE.md`.
- **Immutable Anchors:**
  - Parent FKC-043 commit: `6a45e11dd0b381bdaa44145455f5c3be7504f84b` (Core v1.7.0; strict `6/4`, frozen evaluator `8/2`, coded `9/1`)
  - Exploratory diagnosis and design: `8a9eacd757273cf131043d60f4736576c785f7b8`
  - Registration lock and official-run code: `5776b2136dea572095356bee6401ab65fdba8ab7` (`REGISTRATION_SHA256SUMS`: `PROTOCOL.json` `181615507c0fc00f…`, `HYPOTHESES.json` `3d5236241bbf0718…`)
  - Pinned unchanged primitives: `protomind_core/sk_engine.py`, `protomind_core/verifier.py` (hashes in `PROTOCOL.json`)
  - Archived results: `fkc044/results/` (hashes in `RESULTS.md` and `fkc044/results/SHA256SUMS`)
- **Official Verdicts (per registered kind):** INTEGRITY `H1` SUPPORTED | MECHANISM_CHECK `H2` SUPPORTED | EMPIRICAL `H3` SUPPORTED, `H4` **NOT_SUPPORTED**, `H5` SUPPORTED (2/3); coded total `4/1`.
- **Blind Review:** `fkc044-blind-review` → verdicts **supportable** under the locked criteria (`0 CRIT / 4 MAJ / 2 MIN`, all MAJOR interpretive). The defensible result is a trade-off, not unqualified preservation. See `REVIEW_RECORD.md` §3.
- **Never Modify:** `fkc001/`–`fkc044/` registrations, archived results, verdicts, reviews; `protomind_core/sk_engine.py`, `protomind_core/verifier.py`. Branch the next phase from the final FKC-044 commit.

## Reproduction & Verification Commands

Run from `repo/` (`CPU_ONLY_ZERO_GRADIENT`, Python `3.13.2`). Never write into `fkc044/results/`.

```bash
# Verify a copy of the archive (the verifier writes <results-dir>/verify_report.json; verifying a copy keeps the archived report).
# At any later commit whose Core, runner, verifier and registry equal 5776b21: expect PASS with provenance drift 0 (~280 s, 7 workers).
python -B -u -m fkc044.verify --results-dir <copy-of-fkc044-results> --workers 7

# Strict form (also checks git HEAD == manifest git_head and a clean tree outside fkc044/results/): only at a checkout of 5776b21,
# e.g. a detached worktree with the copied results placed in its fkc044/results/.
python -B -u -m fkc044.verify --results-dir fkc044/results --require-clean --workers 7

# Re-run the confirmatory suite (~351 s wall, 7 workers) into a directory outside the repository; requires a clean tree and the lock.
python -B -u -m fkc044.run --out-dir <dir-outside-repo>
```

Historical phases: `python -B -u fkc044/hist_regressions.py <work_dir> [names]` exports `6a45e11` with `git -c core.autocrlf=false archive` and runs each phase's standalone check. `fkc043` runs without `--require-clean`, because `git rev-parse HEAD` is impossible in an export. All 8 (`fkc036`–`fkc043`) passed during FKC-044.

## Key Verified Findings Entering the Next Phase

1. **The v1.7.0 delete–re-derive cycle is removed in operation.**
   - COHERENT has 0 witness-intact rematerialisations on every seed in E2 and E3, against REVISE_V17's `141`–`721` (E2) and `203`–`1,859` (E3).
   - The admission gate is the operative mechanism: `COHERENT_NO_GATE` has `27`–`350`.
2. **Knowledge is held far more compactly.**
   - E2 median inventory is `653` (REVISE_V17 `1,753`, RAW `2,624`) and operational bytes `0.31 MB` (`0.79`, `1.08`).
   - E2 theory wall time is `5.89 s` (`14.71`, `11.62`).
   - In E3 the inventory is `369` (`1,170`, `3,409`) with non-inferior discovery.
3. **Compaction has an explanatory cost (`H4` NOT_SUPPORTED).**
   - Frozen COHERENT theories explain fewer post-freeze relations by reducing-law joinability: `4,055` of `14,725`, against RAW `4,417` and REVISE_V17 `4,495`.
   - Bounded accessibility with balanced laws (`acc`) is non-inferior within 2 points but below REVISE_V17 on all 7 seeds.
   - Explanations shift from `J` to `S`/`L` routes.
   - The ablations are registered bundles. Removing the gate also restores the v1.7.0 Phase-2 base exemption, and removing the schedule restores largest-first with no examined memory. Both bundles raise `join_r` (mean differences `−0.0288`, `−0.0186`), so the cause is not isolated. Semi-naive Δ is outcome-neutral.
   - Without the margin, `join_r` is lower than RAW's on 6/7 seeds and lower than REVISE_V17's on 7/7.
4. **Thin margins:** H5 discovery vs RAW passed on exactly 6 of 7 seeds (`p = 0.0234`); `acc` vs REVISE_V17 passed by `0.0004` and `0.0009` on two seeds. `discovered_unique` counts expression IDs, including the two seeded primitives.
5. **Finite horizon:** every arm, COHERENT included, still grew from P20 to P24 on every seed. The savings are relative to these comparators over 24 periods, not bounded growth.
6. **Provenance boundary:** the regulation mechanism is a human/research-team design; the Core generated the laws and decisions it regulates, not the mechanism.

## Open Problems and Recommended Directions

1. **Is the `join_r` loss a loss of knowledge or only of its reducing-law form?**
   - Measure which withheld reducing laws would explain the lost relations, and whether each is reachable through retained balanced laws within the bounded procedure.
   - Keep `EVALUATOR_ONLY` separation: the evaluation set must not feed the Core.
2. **Unbundled ablations:** separate the gate from the Phase-2 base-law handling, and the schedule order from the examined-law memory, to isolate the `join_r` cost.
3. **Gate refinement:** admit a reducing law when it shortens explanations that balanced laws make costly (for example, an accessibility-cost criterion), and test whether churn returns.
4. **Schedule effect:** explain why the schedule bundle lowers `join_r`, for example by inspecting the laws `COHERENT_NO_SCHEDULE` retains and COHERENT does not.
5. **Growth over longer horizons:** test whether COHERENT's growth (P20→P24 on every seed) levels off, against size- or coverage-matched comparators and closed-loop ablations.
6. **Generality:** a second environment family or scale, and multi-lifetime trends (FKC `§10`), before any claim of open-ended sustainable growth.
7. **Byte-stable archives:** `fkc044/run.py` and `verify.py` write `summary.json`, `SHA256SUMS` and `verify_report.json` with `Path.write_text`, which produces CRLF on Windows. FKC-044 preserves these bytes with a `-text` attribute; the next runner should write archive files as bytes with LF.
8. **Verifier independence:** an independent reimplementation of the Phase-2 order and the 2-valued entailment re-checks would remove the declared dependence on `protomind_core`.

## Environment Notes

- **Shell:** the Mixdog system shell is Windows PowerShell 5.1, set during FKC-043 after `pwsh` spawn timeouts. Reset it to auto-detection once `pwsh` works again.
- **Profiling:** `py-spy 0.4.4` is installed in user scope (`C:\Users\Home1\AppData\Roaming\Python\Python313\Scripts\py-spy.exe`).
- **Verifier critical path:** with 7 workers on 16 cores, the critical path of a confirmatory verify is the longest E2 seed re-execution.