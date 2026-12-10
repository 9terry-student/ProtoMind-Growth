# FKC-044 Review Record

FKC-043 is preserved at `6a45e11` with strict registered-text tally **`6 SUPPORTED / 4 NOT_SUPPORTED`**, original frozen-evaluator tally **`8 / 2`** and final archived coded tally **`9 / 1`**.

## 1. Remediation of the FKC-043 Independent Review Findings

| FKC-043 finding | FKC-044 remediation | Evidence |
| --- | --- | --- |
| `MAJ-1` gated evaluator changed after a confirmatory attempt printed a verdict | Registry locked before any confirmatory seed runs at any scale; a non-pilot run executes exactly the registered seeds, studies and scale from a clean tree with a locked registry; a defect found after confirmatory results is evaluated as a separately disclosed investigation without replacing the original result (`AGENTS.md` governance) | `run.py` `main`; pre-lock recheck m2 |
| `MAJ-2` Horn-certificate check empty because of a key-name mismatch | Scoped-knowledge records archived under the Core's own keys; every record verified; archived count equals the Core's reported count; non-vacuity minimum (`conditional_horn_certificates_ge 1`); the independent verifier fails when the list is emptied (negative control e) | pilots: 9 conditional Horn certificates verified |
| `MAJ-3` circular primary hypothesis (recovery by the deleting checker) | No hypothesis uses recovery by the deleting procedure as preservation evidence; H4 evaluates frozen theories on post-freeze observations; H2 is registered as a `MECHANISM_CHECK` whose direction follows from DESIGN P2 | `HYPOTHESES.json` `kinds`, `circularity_policy` |
| `m43-1` performance commits after confirmatory outputs | No confirmatory output exists before the lock; any later change is disclosed | `EXECUTION_STATE.md` |
| `m43-2` amendment triggered by a smoke run on a confirmatory seed | Pilot and fixture seeds are disjoint from confirmatory seeds; the runner refuses confirmatory seeds in pilot mode | `PROTOCOL.json` `seeds` |
| `m43-3` gated criteria hard-coded in the runner | Every criterion is computed by `run.py` from measurements and recomputed by `verify.py` | `evaluate_hypotheses`; verifier |
| `m43-4` registered claims unchecked by the verifier | `verify.py` recomputes every registered criterion and fails closed; an independent review of the verifier found remaining gaps (section 2) | section 2 |
| `m43-5` audit isolation by convention | Audits are immutable strict-JSON bytes emitted to an external sink; cycle, revision, snapshot and trace records are not retained or checkpointed; audit cost in a non-checkpointed `audit_ledger` | E1: with/without-sink digests equal; checkpoint has 0 record fields |
| `m43-6` label and diagnostic precision | `REACTIVATE_NOT_PROVED_ENTAILED_2VAL`; rematerialisation split into base and derived with witness status; canonical state digest without wall-clock fields; yoked control removed from the Core | `DESIGN.md` §1, §4 |
| `m43-7` unregistered policy parameters | Every CoreConfig field, every relevant function default, the call-site arguments and the evaluator budgets are registered; E1 compares config fields and defaults with the registry | `PROTOCOL.json` `core_config_fixed`, `function_defaults`, `core_call_site_arguments`, `evaluator_budgets` |
| `m43-8`, `m43-9` weak `H2c` / `H3b` tests | Not carried forward; FKC-044 registers a new, smaller hypothesis set | `HYPOTHESES.json` |
| `m43-10` "bit-for-bit" wording | Checkpoint equality defined as the canonical state digest (sorted-key strict JSON without wall-clock fields) | `ProtoMindCore.state_digest` |

## 2. Pre-Registration Independent Reviews (before the lock; no confirmatory seed executed)

### 2.1 Core v1.8.0 and runner (`fkc044-prelock-review`, read-only reviewer)

- **First pass: `FAIL` (`0 CRITICAL / 3 MAJOR / 7 MINOR`).** Confirmed: gate decisions sound (every replayed decision valid, about 7,000 replays on seed `44027`), semi-naive construction matches DESIGN P3 (every naive-only materialisation explained), non-coherent modes identical to v1.7.0.
  - MAJOR-1: touched reset reset every law examined in the cycle in which it entered (a law rewrites itself), 78–87% of all resets.
  - MAJOR-2: H2 (fewer rematerialisations than REVISE_V17) was largely true by construction (P2); the circularity text was inaccurate.
  - MAJOR-3: hit counts of removed laws, the full snapshot history and write-only trace records were retained in Core state and checkpoints.
  - MINOR: unregistered call-site arguments and evaluator budgets; non-pilot subsets of confirmatory seeds and `--allow-dirty`; "every gate witness" versus sampled expansion witnesses; two checks that could not fail; Core-level counters no longer include online-theory work; DESIGN/code mismatches; H1 minima equal to schedule maxima.
- **Recheck: `PASS`.** All MAJOR and MINOR findings fixed (2,229 of 2,229 touched resets equal an independent D8 recomputation on `pilot_full_v2`; 0 checkpoint record fields; leakage check non-vacuous). Leftovers reported in the recheck (m5 disclosure, base-gate wording, provenance fields of kept laws, E1 probe constants) were fixed by the Lead (`DESIGN.md` M1, M2, cost-accounting note; `HYPOTHESES.json` `kinds`; `AGENTS.md`; `run.py`).

### 2.2 Independent verifier (`fkc044-verify-review`, read-only reviewer)

- **First pass: `FAIL` (`3 CRITICAL / 5 MAJOR / 6 MINOR`).** Six forged archives with regenerated checksums and consistently forged runner fields passed: a REFUTED law injected into a frozen theory (H4 counts doubled), 85 deletion decisions removed from a revision log, E3 `discovered_unique` +400, representation-tree entries deleted, base keys removed from one E2 arm, forged observed values; the verifier also lagged the current Core, runner and registry.
- **Fix round:** deterministic reproduction of every E2 and E3 run with byte-for-byte comparison of every archived member (wall-clock fields excluded), re-proof of every law that is or was operational, recomputation of the Phase-2 candidate list, examined set and touched resets, comparison of every runner observed value, resynchronisation with the current code and registry. The verifier's author was quota-blocked for about 3 h 41 min; the Lead began the same edits, stopped when the author resumed concurrently and handed its edits over, so the runner's author contributed code to the verifier. This weakens author independence and is offset by a fresh independent review of the fixed verifier.
- **Fix-round result (author):** `pilot_full_v2` PASS (468,346 checks, 0 failed); the reviewer's corruptions c1–c7 regenerated on `pilot_full_v2` and the author's controls a–e each exit 1 with a precise mismatch. One evaluation relation of seed 44017 was UNRESOLVED at the registered re-proof budget and PROVED at the tool-DAG budget; the Lead registered the one-retry rule (`PROTOCOL` `e2.evaluation.reproof_rule`) and applied it identically in `run.py` and `verify.py`.
- **Recheck: `FAIL` (0 CRITICAL / 1 MAJOR / 4 MINOR), on `pilot_full_v3`.** All eight earlier findings fixed; regenerated c1–c4, c6, c7 fail with precise mismatches (c7: 18 mismatches including the REFUTED re-proof); control PASS with 468,346 checks. New findings:

| Finding | Severity | Resolution (Lead, after the author's second rejection) |
|---|---|---|
| P2: the verifier re-proved the whole evaluation set and failed any relation not PROVED at the tool-DAG budget, an unregistered rule; a correct archive could fail (one relation needed 6,797,738 of 8,000,000 operations) | MAJOR | Registered `e2.evaluation.full_set_reproof_rule` (verifier-only, not a hypothesis criterion): REFUTED or INVALID_EVIDENCE fails; UNRESOLVED within budget is listed by key without failing |
| Snapshot laws not checked from the archive (H1 "all operational and snapshot laws PROVED without primitive K/S"); limitation text inaccurate | MINOR | `verify_snapshots`: every E3 snapshot law re-proved against its cycle's tool DAG and its status PROVED; laws within the cycle's `active_out_keys`; carried/dormant counts equal the cycle audit; 5-key conservation; theory and revision 5-key cumulative and delta values recomputed from the audits; limitation text corrected |
| `registration_locked_and_clean` also required zero current-tree drift, unlike the runner's manifest-only definition | MINOR | Manifest-only, as in the runner; current-tree drift fails only under `--require-clean` |
| Forged internally consistent wall times flipped the H3 wall comparison and passed (n1b) | MINOR | Registered `measurement_definitions.theory_wall_reproduction`: the verifier reports per seed the archived and re-executed wall differences and their sign agreement; disagreement is reported, not failed (wall time depends on load) |
| Forged secondary diagnostics passed (n2: `law_shape_final`, E3 `audit_counts`, E1 `revise_v17_state_digest`) | MINOR | Registered `measurement_definitions.law_shape_final` and `audit_counts`; the verifier recomputes both from the archive for every E2 and E3 arm and compares `revise_v17_state_digest` with its live REVISE_V17 fixture run |
| `count_fail(rep, "seed=")` also matched E1 locations | non-blocking | Study gate-witness failures counted over the registered study seeds' locations only |
| Working-tree check under `--require-clean` would count the untracked `fkc044/results/` as dirty (found by the Lead) | — | Untracked results directory excluded, as in FKC-043 |

`MAINTAIN_UNESTABLISHED_3VAL` is not re-checked; all study revision audits use the 2-valued mode, whose label rules reject it.

- **Second recheck (fixes only): `PASS`.** All seven fixes hold. The reviewer called `verify_snapshots` directly on its own re-execution of seed 44017 E3 COHERENT: 0 mismatches on the unmodified archive, and each of 8 mutations was caught by the intended check. The `--require-clean` tree filter flags modified files and ignores only `fkc044/results/`. Two new MINOR findings were fixed by the Lead before the lock:
  - Snapshot violations are now added to the recomputed `studies_law_violations_eq` (same definition as the runner: non-PROVED or K/S snapshot laws plus 5-key conservation failures of `status_5key_cum` and `theory_5key_cum`).
  - Report labels: every `runner_vs_recomputed` check now records the verifier's value as `recomputed` and the runner's as `expected`. This covers the new `law_shape_final` and `audit_counts` checks, the older E3 checks and the E2/E3 integrity checks.
- Not blocking (reviewer): snapshot laws are checked as a subset of the cycle's active laws; the registry does not define which active laws a snapshot holds, and forged archives are caught by the comparison with the re-execution. The snapshot and 5-key checks fire only on a Core defect, since a forged archive fails the re-execution comparison first.
