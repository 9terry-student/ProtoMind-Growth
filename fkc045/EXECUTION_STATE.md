# FKC-045 Execution State & Cost Ledger

Branch `research/protomind-fkc-045-knowledge-retention-accessibility`, parent `325dfeaa13510ad055cb1334150f73892be9f5e8` (final FKC-044). `CPU_ONLY_ZERO_GRADIENT`. Times are measured wall-clock seconds unless marked process-seconds (`time.process_time()`); scratch outputs live under the session scratch directory and are not research artifacts unless committed.

## Commit Lineage

| commit | content |
|---|---|
| `325dfea` | parent (FKC-044 final; Core v1.8.0) |
| `2d67c4d` | exploratory diagnosis scripts and results (`fkc045/diagnostics/`); its `core.py` still contained the later-removed use-relative prototype |
| `9c1884d6ce15c27442835723dcd20722a5e744bc` | registration lock, Core v1.9.0 and official run/verifier code |

## Stage Status

| stage | status |
|---|---|
| exploratory diagnosis (`DESIGN.md` §1) | done for 44123, 45007, 45013, 45053; 45061 cancelled (below) |
| Core v1.9.0 (ERE, isolating switches) | implemented; equivalence with v1.8.0 checked |
| runner `fkc045/run.py`, loss anatomy `fkc045/anatomy.py` | implemented; smoke and pilot below |
| verifier `fkc045/verify.py`, negative controls | authored by agent `fkc045-verifier` after a provider rate-limit interruption and finalized by Lead; final small pilot and all nine archive controls passed |
| historical regressions and FKC-044 reproduction | done (8/8 PASS; FKC-044 PASS on the second attempt) |
| pre-lock independent review | runner budget and balanced-S coverage rechecks passed; remaining verifier findings reproduced and fixed; final controls passed (`REVIEW_RECORD.md` §1–2) |
| registration lock | registry hashes fixed in `registry/REGISTRATION_SHA256SUMS` |
| confirmatory run | one completed attempt on the locked code; no confirmatory seed executed before the lock |
| strict verification and blind review | complete; strict PASS, 2,062,870 checks / zero failures / zero provenance drift; independent statistical reconstruction agreed on all 21 tests |

## Measured Ledger (pre-registration)

| run | seeds / scale | arms | wall | outcome |
|---|---|---|---|---|
| `diag_full` (factorial, 5 workers) | 44123, 45007, 45013, 45053 / 1.0 | 12 | per seed 45.3, 728.1, 651.4, 170.8 | completed |
| `diag_full` seed 45061 | 45061 / 1.0 | 12 | cancelled after 78 min 38 s (task total) | **cancelled**: worker at 2.5 GB inside an expansion-gate entailment search; no result kept |
| `diag_u1` (use-relative prototype) | 4 seeds / 1.0 | 6 | 27.7, 436.7, 635.4, 143.4 | completed; prototype rejected (`DESIGN.md` §1.3) |
| `diag_e1` (ERE) | 4 seeds / 1.0 | 5 | 28.2, 321.1, 331.2, 102.5 | completed |
| ERE closed-loop smoke | 45083 / 0.5 | ERE | not recorded | 0 revision replay failures, 3 revision cycles |
| equivalence `equiv1` (v1.8.0 vs working Core) | 45083 / 0.5 | 6 FKC-044 arms | ≈ 13 | `EQUIV_ALL_OK` |
| equivalence `equiv2` | 45077, 45083 / 1.0 | 6 | ≈ 176 | `EQUIV_ALL_OK` (before the last cycle-audit fields) |
| equivalence `equiv3` | 45077, 45083 / 1.0 | 6 | 179 | `EQUIV_ALL_OK` (final audit fields) |
| failed launch `equiv3` | — | — | 0.6 | argument error (PowerShell dropped an empty argument); rerun above |
| runner smoke `smoke1` (E2, E3) | 45077 / 0.3 | all | 15.2 (14.5 process-s) | all integrity failure counters 0; 12 experience witnesses per ERE arm |
| runner smoke `smoke_e1` (E1) | fixture 44987 / 0.5 | ERE, REVISE_V17 | 46.7 (34.4 process-s, main process only) | every E1 criterion met |
| pilot `pilot1` (E1, E2, E3; 2 workers) | 45077, 45083 / 1.0 | all | 696.7 run wall; 896.3 process-s (E1 main process plus seeds; E1 equivalence subprocesses not yet counted) | integrity counters 0; superseded by `fkc045_pilot2` after the review fixes |
| loss anatomy on `pilot1` | 2 seeds | COH18, ERE vs REVISE_V17 | not recorded (< 2 min) | replay and countermodel-check failures 0; fate ordering defect found by review |
| historical regressions `hist045_a` (`fkc044/hist_regressions.py`) | fkc043…fkc036 exports | — | 1,226 (fkc043 806.9, fkc042 119.8, fkc041 8.6, fkc040 30.8, fkc039 139.9, fkc038 65.6, fkc037 27.0, fkc036 27.7) | **8/8 PASS**, every `run.zip` hash equal |
| FKC-044 reproduction attempt 1 (`fkc044.verify`, `325dfea` export, 3 workers) | 7 confirmatory seeds | — | 405.6 | **FAIL (environment)**: 12 mismatches, all from the export: the committed `verify_report.json` is not a runner file listed in SHA256SUMS, and the git-less export cannot `git archive` the v1.7.0 parent for the E1 equivalence (11 dependent checks) |
| FKC-044 reproduction attempt 2 (same, export without the later `verify_report.json`, `GIT_DIR` = repository) | 7 seeds | — | 417.9 | **PASS**: 576,385 checks, 0 failed, provenance drift 0; verdicts H1, H2, H3, H5 SUPPORTED, H4 NOT_SUPPORTED (as archived) |
| pre-lock review fix round: runner smoke `smoke2` (E2, E3) | 45077 / 0.3 | all | 14.8 (14.3 process-s) | experience witness failures 0 with the strengthened checks; written into a pre-existing scratch folder of an earlier phase (its older `run.zip` left untouched); the runner now refuses non-empty output folders |
| watchdog cancellation test | 45077 / 0.3, limit 2 s, interval 1 s | — | ≈ 5 | worker terminated at 2.1 process-s, progress record `exceeded: true`, `BrokenProcessPool` raised as designed |
| forged-endpoint probe (review MAJOR 2) | `pilot1` 45083 ERE audits | — | < 10 | genuine audits pass; forged counterfactual endpoints fail with `nf_without_mismatch` |
| pilot `fkc045_pilot2` (before final review fixes; 2 workers) | 45077, 45083 / 1.0 | all | 750.5 run wall; 1,015.8 process-s (E1 82.5 incl. 50.9 equivalence subprocesses; seeds 226.4 and 706.9) | integrity counters 0; outcome values identical to `pilot1`; loss anatomy re-run with the fixed fate ordering |
| CPU shutdown and archive regressions | controlled clock and I/O faults; no rollout | — | 0.311 failing, 0.293 passing (test wall) | 3 regressions: CPU overshoot during ZIP close or within a rounding interval, unreadable progress during cancellation, and a failed temporary progress publish |
| reduced pilot verifier (`fkc045_verify_current_p03`, 1 worker) | 45077 / 0.3, E1 fixture 44987 / 0.5 | all | 93.14 verify wall | 15,347 checks; 0 failures; 391 prospective relations proved; 0 leakage |
| full pilot2 verifier before independent-review fixes (2 workers) | 45077, 45083 / 1.0, E1 fixture 44987 / 0.5 | all | 613.59 verify wall | 525,157 checks, 0 failures; four descriptive provenance differences from subsequent edits; not a strict verify |
| final-pool runner pilot `fkc045_ere_final_pool_p03` (1 worker) | 45077 / 0.3, E1 fixture 44987 / 0.5 | all | 51.28 run wall; 84.42 process-s | E1 coverage: 200 probes including 36 random additions, 0 disagreements; H1 unmet only on the two confirmatory provenance criteria; SHA256 and ZIP CRC checks passed |
| audit-coverage runner pilot `fkc045_gate_coverage_p03` (1 worker) | 45077 / 0.3, E1 fixture 44987 / 0.5 | all | 51.19 run wall; 84.88 process-s | per-operator `S` totals reconciled in all seven ERE cycles (43 reducing, 4 balanced); all 43 reducing decisions were sampled, so an unsampled omission needs a separate control |
| final pre-lock controls (2 workers) | `fkc045_gate_coverage_p03` and controlled fixtures | all | 612 run wall; clean replay 76.44 wall | clean replay: 15,451 checks, 0 failures, one descriptive verifier hash difference; nine forged archives rejected at targeted checks; focused provenance, gate coverage, and review regressions passed |

Wall-clock values of the diagnosis runs are per seed inside a multi-worker pool and overlap; their process-seconds were not measured (diagnosis runs predate the process-time ledger).

## Registered Confirmatory Compute Budget

PROTOCOL `execution` is authoritative (ceiling 172,800 process-seconds, accounting rule, overrun rule).

## Locked Execution

| operation | measured time | outcome |
|---|---|---|
| E1/E2/E3 confirmatory suite; 7 workers; full scale | 1,478.086 s wall; 4,840.357 process-s | all seven registered seeds completed on the first attempt; E1 69.061 process-s; H1 supported |
| `verify --require-clean --workers 7` | 2,313.97 s wall (verification CPU not measured) | PASS: 2,062,870 checks, zero failures, zero provenance drift |
| blind scientific review | agent compute not separately metered | supportable under locked criteria; independently reconstructed seven seed panels and 21 statistical contrasts; limits in `REVIEW_RECORD.md` §3 |
| registered loss anatomy on the archived confirmatory run | 33.6 s wall (CPU not measured) | 7 seeds; no proof-replay or countermodel validation failures; descriptive only |

Per-seed process-seconds in registry order: `1436.828, 1096.750, 1022.234, 246.672, 601.016, 173.062, 194.734`. Runner CPU excludes strict verification, review, and separately run loss anatomy. No gradients or GPU runs were used.

## Environment Notes

Windows, PowerShell 5.1, Python 3.13. Empty string arguments are dropped when PowerShell 5.1 calls native programs; pass explicit values.
