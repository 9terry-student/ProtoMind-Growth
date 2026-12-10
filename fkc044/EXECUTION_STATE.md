# FKC-044 Execution State & Cost Ledger

- **Phase:** `FKC-044` — Autonomous Knowledge Revision and Regulation of Knowledge Growth (`protomind_core` **v1.8.0**)
- **Branch:** `research/protomind-fkc-044-construction-revision-interaction` (parent `6a45e11dd0b381bdaa44145455f5c3be7504f84b`, FKC-043 final)
- **Status:** **CONFIRMATORY RUN, STRICT VERIFY, BLIND REVIEW AND DOCS COMPLETE** — registration locked at `5776b21` before any confirmatory seed; one confirmatory attempt (no cancellation, no retry); `fkc044/verify.py --require-clean` `PASS`; blind review `SUPPORTABLE`. The final preservation follows this commit: push, incremental bundle `6a45e11..<final>`, Google Drive mirror and API checksum upload.
- **Compute Mode:** `CPU_ONLY_ZERO_GRADIENT` (Python `3.13.2`, Windows 11, 16 logical cores, 32 GB RAM, single-threaded worker processes, `0` gradient calls, `0` GPU use)
- **Seeds:** confirmatory `[44101, 44111, 44119, 44123, 44129, 44131, 44159]` (executed once, after the lock) | pilot `[44017, 44021, 44027]` | E1 fixture `44029` | exploratory diagnosis `43019`, `43049`, `44017`, `44021`

## Commit Lineage

| Commit | Role | Notes |
| --- | --- | --- |
| `6a45e11dd0b381bdaa44145455f5c3be7504f84b` | FKC-043 final snapshot (parent) | Core v1.7.0; strict `6/4`, frozen evaluator `8/2`, coded `9/1` |
| `8a9eacd` | Exploratory diagnosis and design | `fkc044/diagnostics/{diag_churn_v170,summarize_churn}.py`, `results/diag_v170_*.json.gz`, `fkc044/DESIGN.md`; committed before any v1.8.0 code |
| `53ca75e` | Core v1.8.0, runner, verifier, registry draft, pre-lock review remediation (pre-lock checkpoint) | Registry written after the Core implementation (deviation from the FKC-043 registry-before-code order; disclosed); no confirmatory seed executed |
| `88f9b04712134caff7c6e6ee69b3dade06ca2c5b` | Verifier recheck fixes and registry definitions (last pre-lock commit) | `full_set_reproof_rule`, `theory_wall_reproduction`, `law_shape_final`, `audit_counts` registered; `run.py` and the Core unchanged since `53ca75e` |
| `5776b2136dea572095356bee6401ab65fdba8ab7` | **Registration lock** and code of the official run | `REGISTRATION_SHA256SUMS`: `PROTOCOL.json` `18161550…`, `HYPOTHESES.json` `3d523624…`; manifest `git_head` of the confirmatory run, `code_or_registry_dirty: false`, `dirty_files: []` |
| `79a83018d2dee980345e2f8cbe07fd4320a900b3` | Confirmatory results, verification report, blind review and documentation (pushed) | `fkc044/results/`, `RESULTS.md`, `RESUME_HANDOFF.md`, `REVIEW_RECORD.md` §3, `DESIGN.md` wording. Git stored the three CRLF text results (`summary.json`, `SHA256SUMS`, `verify_report.json`) LF-normalised, so their blobs in this commit differ from the archived bytes. |
| *(this commit)* | Byte-exact results | `fkc044/.gitattributes` `results/** -text` and a renormalised index. The git blobs now equal the archived bytes (`git hash-object --no-filters` = index blob for all three), so `SHA256SUMS` holds for any checkout. |

## Stage Status & Measured Wall-Clock Ledger

| Step | Code state | Status | Wall time | Key output |
| --- | --- | --- | ---: | --- |
| Diagnostic smoke | v1.7.0 (`6a45e11`) + instance wrapper, seed `44017`, scale `0.2` | `DONE` | `1.53 s` | Instrumentation runs |
| Diagnosis `43019` | same, scale `1.0` | `DONE` | `789.3 s` (inner `781.74 s`) | Reproduces FKC-043 archived counter `[0,7,43,342,2402,13188]` |
| Diagnosis `43049` | same, scale `1.0` | `DONE` | `270.4 s` (inner `267.54 s`) | Reproduces FKC-043 P20/P24 `7,936` / `32,949` |
| Diagnosis `44017`, `44021` | same, scale `1.0` | `DONE` | `28.8 s`, `33.6 s` | `DESIGN.md` §1 |
| `smoke_v18` | v1.8.0 working tree, seed `44017`, 8 periods, 15,000 allocs/period | `PASS` | `7.7 s` | 4 modes run; checkpoint digest round-trip `True` |
| v1.7.0 equivalence | `fkc044/diagnostics/run_equiv.py`, seeds `44017`, `44021`, scale `1.0`, arms FRESH/RAW/REVISE | `PASS` | `248.9 s` | `EQUIV_ALL_OK` (every digest field identical; 6/6 revision cycles) |
| `pilot_smoke` | `fkc044/run.py --pilot`, seed `44017`, scale `0.5`, E1+E2+E3 | `DONE` (3 E1 defects found) | E1 `42.53 s`, E2 `57.11 s`, E3 `9.25 s` | `audit_isolation_digest_equal False`, `checkpoint_audit_keys_eq 2`, `checkpoint_roundtrip_digest_equal False` |
| Fix | audit cost moved from checkpointed `ledger` to non-checkpointed `OnlineTheory.audit_ledger` | `DONE` | — | `run.py` `theory_wall` and PROTOCOL `theory_wall_sec` definition updated |
| `pilot_e1` | E1 only, scale `0.5` | `PASS` | `42.93 s` | All E1 observed values pass (83 gate witnesses, 9 conditional Horn certificates, v17 diff `0`) |
| `pilot_full` | `fkc044/run.py --pilot`, seeds `44017`, `44021`, `44027`, scale `1.0`, 3 workers | `DONE` | run wall `917.8 s`; E1 `44.99 s`; E2 `46.03`, `183.83`, `474.11 s`; E3 `102.66`, `128.04`, `397.85 s` | No runner/Core defect; integrity criteria pass except the pilot-mode items (`registered_seeds_and_scale_ok`, `registration_locked_and_clean`, `studies_revision_cycles_checked_ge 126 < 294` for 3 seeds) |

| `hist_044_a` | `fkc044/hist_regressions.py`, fkc043..fkc036 from `git archive` exports | `FAIL` (fkc043 only) | `11 m 54 s`; fkc043 `35.22 s`, fkc042 `200.88 s`, fkc041 `12.31 s`, fkc040 `49.22 s`, fkc039 `203.51 s`, fkc038 `112.49 s`, fkc037 `42.38 s`, fkc036 `58.16 s` | fkc042..fkc036 `PASS`, all `run.zip` hashes equal; fkc043 `--require-clean` calls `git rev-parse HEAD`, impossible in an export and bound to the run-time HEAD `e586c9a`; harness changed to run fkc043 without that flag |

| `verify.py` development | agent `fkc044-verifier`; `pilot_full` and `pilot_smoke` targets, 5 negative controls on scratch copies | `DONE` | `pilot_full` verify `231 s` (per seed `17.6`, `43.3`, `95.6 s`, E1 live probes and v17 equivalence ≈ `85 s`); control runs not separately timed | `pilot_full` 59,215 checks, 0 failed, 1 provenance-drift item; `pilot_smoke` fails on the 3 pre-fix E1 values (stale runner output, detected correctly); controls (a)–(e) each exit 1 with a precise mismatch |
| Runner fix | `run.py` counted base-gate witnesses only for non-materialised classes, skipping class `L` (H1 registers "every archived gate witness replays") | `DONE` | — | Found by the verifier (31 vs 30 witnesses on the E1 fixture) |

| `hist_044_b` | fkc043 from `6a45e11` export, without `--require-clean` | `PASS` | `1,092.08 s` (inner `1,082.84 s`; CPU shared with agents) | `tally=9/10`, `replay=True`, `nf_fallback=172`; with `hist_044_a` all eight historical phases pass |
| Pre-lock review | agent `fkc044-prelock-review` (read-only; probes on pilot seeds at scale 1.0) | `FAIL` (0 CRITICAL / 3 MAJOR / 7 MINOR) | not separately timed | Gate soundness, P3 and v1.7.0 equivalence confirmed; findings below |
| Fixes | Core, runner, registry, DESIGN | `DONE` | — | See "Pre-lock review remediation" |
| `pilot_e1_v2` | E1 only, scale `0.5`, after the fixes | `PASS` | `44.47 s` | All E1 criteria pass; v17 diff `0`; 87 gate witnesses (class `L` now included) |

| `pilot_full_v2` | `fkc044/run.py --pilot`, seeds `44017`, `44021`, `44027`, scale `1.0`, 3 workers, after the fixes | `DONE` | run wall `828.0 s`; E1 `45.01 s`; E2 `44.36`, `182.09`, `488.93 s`; E3 `108.50`, `131.17`, `293.42 s` | Integrity criteria pass except the pilot-mode items; E2 leakage `0` with `11,453`–of–`13,260` (44027) endogenous ground keys present in the evaluator's freeze map (non-vacuous); join_r non-inferiority 0/3 seeds |
| `verify.py` review | agent `fkc044-verify-review` (read-only) on a copy of `pilot_full` | `FAIL` (3 CRITICAL / 5 MAJOR / 6 MINOR) | unmodified verify `216 s` | Six forged archives passed (REFUTED law in a frozen theory, 85 deletions removed, E3 discovery +400, rep-tree pruning, base-key removal, forged observed values); fix round issued (deterministic reproduction of E2/E3, re-proof of every operational law, revision-log completeness, observed-value comparison) |
| Pre-lock recheck | agent `fkc044-prelock-review` on `pilot_full_v2`, `pilot_e1_v2` and the working tree | `PASS` | not separately timed | MAJOR-1..3 and m1–m4, m6, m7 fixed (2,229 of 2,229 touched resets match an independent D8 recomputation); m5 and three wording leftovers (base-gate W in DESIGN M1 and MECHANISM_CHECK text, provenance fields of kept laws, E1 index-probe constants) then fixed by the Lead |
| Quota interruption | `fkc044-verifier` fix round | `INTERRUPTED` | about 3 h 41 min | Provider quota exhausted for the agent model; the Lead began the same edits, the agent resumed concurrently; the Lead stopped and handed its edits to the agent for reconciliation (single writer) |

| `verify.py` fix round | agent `fkc044-verifier` (resumed after the quota interruption; reconciled the Lead's overlapping edits into one implementation) | `DONE` | `pilot_full_v2` verify `478 s` with 7 workers (critical path: seed 44027 E2 re-execution `280 s`); 12 control passes in three concurrent batches, about `39 min` wall | 468,346 checks, 0 failed, 4 provenance-drift items; reviewer corruptions c1–c7 and controls a–e each exit 1 with a precise mismatch; one evaluation relation UNRESOLVED at the registered re-proof budget and PROVED at the tool-DAG budget |
| Re-proof rule | Lead: PROTOCOL `e2.evaluation.reproof_rule` (retry a non-PROVED sampled relation once with the tool-DAG budget), applied identically in `run.py` and `verify.py` | `DONE` | — | Avoids a budget-limited relation failing H1 while not hiding falsity (a relation PROVED by neither budget still fails) |

| `pilot_full_v3` | final code and registry, seeds `44017`, `44021`, `44027`, scale `1.0`, 3 workers | `DONE` | run wall `741.75 s`; E1 `45.06 s`; E2 `34.35`, `124.31`, `371.34 s`; E3 `72.66`, `115.41`, `324.63 s` | Integrity criteria pass except the pilot-mode items |
| `verify_v3` | `fkc044/verify.py` on `pilot_full_v3`, 4 workers, without `--require-clean` | `PASS` | `613.78 s` | 468,346 checks, 0 failed, provenance drift 0 |
| verify-review recheck | agent `fkc044-verify-review` on a copy of `pilot_full_v3` and regenerated corruptions | `FAIL` (0 CRITICAL / 1 MAJOR / 4 MINOR) | agent runs not separately metered | Earlier eight findings fixed; new findings and their resolution in `REVIEW_RECORD.md` §2.2 |
| Recheck fixes | Lead (the author's second rejection): full-set re-proof rule, snapshot-law checks, manifest-only registration flag, wall-clock sign report, secondary-diagnostic checks, study-seed failure count, results-directory exclusion | `DONE` | — | `PROTOCOL` `e2.evaluation.full_set_reproof_rule`, `measurement_definitions.theory_wall_reproduction`, `law_shape_final`, `audit_counts` added; `run.py` unchanged |
| `verify_v4` | updated `verify.py` on `pilot_full_v3`, 7 workers, without `--require-clean` | `PASS` | `434.02 s` | 567,484 checks, 0 failed; drift 2 (`PROTOCOL.json`, `fkc044/verify.py`, both edited after the pilot); 98,417 snapshot laws re-proved; full-set re-proof 5,938 relations, 1 budget escalation, 0 REFUTED/INVALID, 0 UNRESOLVED; wall-sign agreement 3/3 |
| Recheck corruptions | updated `verify.py` on the reviewer's `n2_secondary_fields` and `n1b_wall_clock_h3_flip`, 6 workers each, concurrently | n2 `FAIL` (as intended), n1b `PASS` | `536.21 s`, `535.13 s` | n2: exactly the 4 forged fields (`law_shape_final` E2 and E3, E3 `audit_counts`, E1 `revise_v17_state_digest`); n1b: `wall_clock_reproduction` sign agreement 0/3 reported, not failed, as registered |
| verify-review second recheck | agent `fkc044-verify-review` (fixes only) | `PASS` | agent runs not separately metered | Two new MINOR findings (snapshot violations missing from the H1 law-violation count; swapped report labels) fixed by the Lead |
| `verify_v5` | final `verify.py` on `pilot_full_v3`, 7 workers, without `--require-clean` | `PASS` | `443.33 s` | 567,484 checks, 0 failed; drift 2 (`PROTOCOL.json`, `fkc044/verify.py`) |
| Registration lock | `5776b21`; `git status --porcelain --untracked-files=all` empty | `DONE` | — | No confirmatory seed executed before this commit |
| **Confirmatory run** | `python -B -u -m fkc044.run --out-dir fkc044/results` at `5776b21` (registered seeds, scale `1.0`, 7 workers, `CONFIRMATORY`) | `DONE` (single attempt, 2026-12-10 17:31:52–17:37:43 KST) | run wall `351.107 s`; E1 `46.26 s`; per-seed E2+E3 process wall `216.88`, `264.53`, `261.43`, `109.74`, `93.73`, `303.96`, `244.90 s` | Runner verdicts H1 `SUPPORTED`, H2 `SUPPORTED`, H3 `SUPPORTED`, H4 `NOT_SUPPORTED`, H5 `SUPPORTED` |
| **Strict verification** | `python -B -u -m fkc044.verify --results-dir fkc044/results --require-clean --workers 7` | `PASS` | `279.81 s` | 576,392 checks, 0 failed, provenance drift 0; recomputed verdicts identical; full-set re-proof 14,725 relations, 3 budget escalations, 0 REFUTED/INVALID, 0 UNRESOLVED; wall-sign agreement 7/7 |
| `fkc001`–`fkc043` integrity | `git diff --stat 6a45e11 5776b21 -- fkc001 … fkc043` | `PASS` | — | Empty diff; historical regressions `hist_044_a`/`hist_044_b` (8/8 `PASS`) ran on `6a45e11` exports, which these directories still equal |
| Blind review | agent `fkc044-blind-review` (fresh reviewer, read-only) | `SUPPORTABLE` (0 CRITICAL / 4 MAJOR / 2 MINOR) | agent runs not separately metered | Recorded verdicts supportable; MAJOR findings interpretive (trade-off, mechanism-check limits, finite horizon, pilot-informed registration); dispositions in `REVIEW_RECORD.md` §3 |
| Forgery re-run | final `verify.py` (code of `5776b21`) on the reviewer's c1–c4, c6, c7 (pilot-based copies), 7 workers, two at a time | all 6 `FAIL` (as intended) | `≈ 23 min` wall (each pass `455`–`463 s`) | Mismatch counts c1 6, c2 11, c3 10, c4 1, c6 8, c7 19; drift 2 on each copy (pilot manifest) |
| Mirror pre-check | `git -c core.autocrlf=false archive` of `79a8301` compared with `fkc044/results/SHA256SUMS` | `FAIL` → fixed | — | `summary.json` mismatch. `run.py` and `verify.py` write text with `Path.write_text` (CRLF on Windows), and git LF-normalised the three text results on commit. Fixed without touching the archived bytes by a `-text` attribute and a new commit (no history rewrite). A partial mirror folder `protomind_fkc_044_79a8301`, created by the failed attempt before its checksum file, was removed. |
| Post-review documentation | Lead: `RESULTS.md`, `RESUME_HANDOFF.md`, `REVIEW_RECORD.md` §3; `DESIGN.md` A2 and P2 wording | `DONE` | — | Code, registry and results unchanged |

### Pre-lock review remediation (before registration; no confirmatory seed executed)

| Finding | Decision and change |
| --- | --- |
| MAJOR-1 touched reset reset every law examined in the cycle it entered (self-match) | Fixed to D7/D8: laws examined in this cycle are touched only by Phase-3 reactivations; laws examined earlier by every law that entered this cycle (`OnlineTheory.refresh`, `revise_knowledge_state` returns `reactivated_keys`) |
| MAJOR-2 H2 largely true by construction (P2); circularity text inaccurate | H2 now counts witness-intact rematerialisation only and is registered as `MECHANISM_CHECK`; H3–H5 are the empirical hypotheses; circularity policy rewritten |
| MAJOR-3 removed-law records and write-only traces retained in Core state and checkpoint | Snapshot history and trace records emitted to the audit sink; only the latest snapshot retained; COHERENT hit counts restricted to active and dormant laws; E3 `final_op_bytes` includes hit counts and the latest snapshot; checkpoint check covers audit, snapshot-history and trace fields |
| m1 call-site arguments and evaluator budgets unregistered | `PROTOCOL.core_call_site_arguments`, `PROTOCOL.evaluator_budgets` (runner reads the latter) |
| m2 non-pilot subsets of confirmatory seeds and `--allow-dirty` | Removed: non-pilot runs execute exactly the registered seeds, studies and scale from a clean tree with a locked registry |
| m3 "every gate witness" vs sampled expansion witnesses | H1 text states the archived set |
| m4 vacuous mutating-sink check and self-referential E2 leakage check | Mutating sink removed (bytes are immutable; with/without-sink digest kept); leakage now compares evaluation keys with every ground key the endogenous state observed up to the freeze |
| m5 Core `revision_*` and `endo_*` counters no longer include online theory work | Disclosed; `OnlineTheory.ledger` is the source |
| m6 DESIGN/code mismatches | DESIGN D8, M3, M4, P2–P4, C1 corrected, C5 added; `expand_equational_knowledge` docstring corrected |
| m7 H1 minima equal schedule maxima | Replaced by exact coverage (every executed refresh produced its audits, E2 arms executed the stream's refresh count) plus non-vacuity minima |

Cumulative measured wall before registration:
- Single-threaded processes: diagnosis `1,123.6 s`, smoke `7.7 s`, equivalence `248.9 s`, pilots `108.9 s + 42.9 s + 1,377.6 s` (pilot_full: E1 plus the six per-seed study processes), historical regressions `714 s + 1,092.08 s`, `pilot_e1_v2` `44.47 s`, `pilot_full_v2` `1,293.47 s` (E1 plus six study processes; run wall `828.0 s`), `pilot_full_v3` `1,087.76 s` (run wall `741.75 s`) ≈ **`7,142 s` (≈ 119 CPU-min)**.
- Multi-process verifier passes, run wall only (per-worker sums not measured): development `231 s`, `pilot_full_v2` `478 s`, `verify_v3` `613.78 s`, `verify_v4` `434.02 s`, corruptions n2 `536.21 s` and n1b `535.13 s` (run concurrently), 12 controls ≈ `2,340 s` in three concurrent batches ≈ **`5,168 s` run wall**. Later passes: `verify_v5` `443.33 s` (just before the lock); after the lock, the confirmatory strict verification `279.81 s` and the post-run forgery re-run ≈ `1,380 s` (6 passes, two at a time).
- Reviewer and agent probe runs are not metered.
- None of this is charged to the confirmatory ceiling, which applies to the confirmatory run.

## Pilot Observations (non-confirmatory, n = 3; exact one-sided Wilcoxon minimum p = 0.125)

These numbers informed the compute budget. Margins, thresholds, comparators and seed counts were not changed in response to them. H2's endpoint and kind, and H1's effective re-proof rule (one retry with the tool-DAG budget), did change before the lock. The registration is therefore prospective for the confirmatory seeds but not blind to pilot outcomes. H2 was re-specified because the pre-lock review showed, partly with these pilot audits, that the registered H2 was largely true by construction (see "Pre-lock review remediation"); the re-specification narrows the measured quantity to witness-intact rematerialisation and removes H2 from the empirical tally, it does not make a pass more likely.

| Contrast (COHERENT vs comparator) | Per-seed diffs (44017, 44021, 44027) | Direction |
| --- | --- | --- |
| H2 rematerialised, REVISE_V17 − COHERENT | `489`, `938`, `1,589` | 3/3 favour COHERENT |
| H3 final inventory, RAW − COHERENT | `1,302`, `10,105`, `22,992` | 3/3 |
| H3 final inventory, REVISE_V17 − COHERENT | `190`, `5,742`, `7,556` | 3/3 |
| H3 theory wall, REVISE_V17 − COHERENT | `3.29 s`, `41.54 s`, `49.73 s` | 3/3 |
| H4 acc rate + 0.02 vs RAW | `0.0173`, `0.0248`, `0.0380` | 3/3 non-inferior |
| H4 acc rate + 0.02 vs REVISE_V17 | `0.0189`, `0.0103`, `−0.0173` | 2/3 |
| H4 join_r rate + 0.02 vs RAW | `−0.0033`, `−0.0073`, `0.0061` | 1/3 |
| H4 join_r rate + 0.02 vs REVISE_V17 | `0.0010`, `−0.0170`, `−0.0011` | 1/3 |
| H5 discovered_unique + 2% vs RAW | `0.80`, `−36.04`, `303.12` | 2/3 |
| H5 discovered_unique + 2% vs REVISE_V17 | `102.72`, `4.14`, `325.66` | 3/3 |

The pilot `join_r` loss (raw join_r rate exceeds COHERENT by `0.023`, `0.027`, `0.014`) is tied to the admission gate: COHERENT vs COHERENT_NO_GATE join_r diffs `−0.018`, `−0.036`, `−0.020`, whereas NO_DELTA and NO_SCHEDULE are within `0.0006`. The gate withholds laws that are accessible through balanced laws (`EQ`, `S`), which the `join_r` procedure (reducing laws only) does not use. H4 keeps both procedures as registered.

## Registered Confirmatory Compute Budget

`PROTOCOL.json → execution`: ceiling `86,400` CPU-s (sum of worker E2+E3 wall plus E1); projected overrun cancels the attempt, which is recorded as cancelled.

Measured confirmatory cost: E1 `46.26 s` + per-seed E2+E3 `1,495.16 s` = **`1,541.42` process-seconds (1.8 % of the ceiling)**, in the registered unit (summed elapsed time of single-threaded processes, not metered CPU time); run wall `351.107 s`. Strict verification: `279.81 s` run wall with 7 workers (per-worker sum not measured).

## Environment Notes

- During FKC-043 the Mixdog shell setting was switched from `pwsh` (spawn timeouts) to Windows PowerShell 5.1; the user may switch it back.
- `py-spy 0.4.4` is installed in user scope (FKC-043 profiling).
- A foreign process (`C:\pm-ag-workspace\...\run.py --publish`) observed on the machine is not part of this research and was not touched.
