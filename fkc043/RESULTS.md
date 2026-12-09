# FKC-043 Official Experimental Results — Autonomous Knowledge Revision and Sustainable Knowledge Development

- **Phase:** `FKC-043` (`protomind_core` **v1.7.0**, pure untyped `{S, K}` combinatory logic, zero heterogeneous fusion)
- **Branch:** `research/protomind-fkc-043-autonomous-knowledge-rev`
- **Parent Phase (FKC-042, preserved immutably):** `bbc00b99d4d6074dbce43a6f0b5b557f552fd8bf` (Core v1.6.0; strict registered-text tally `7/10`, archived coded tally `9/10`)
- **Prospective Registration Lock:** `aff2420a6bd3151a07ceed90a114817b5e931781` (one disclosed pre-run amendment to E2: `be0e952`, see §0.2)
- **Code Commit of the Official Run:** `e586c9a509518b4a514ac8c80b4d68e28c4c4acc` (`code_or_registry_dirty: false`, `dirty_files: []`, `pinned_hashes_ok: true`). The Core v1.7.0 freeze commit was `1f17b55`; three later commits (`7aa4806`, `1fab48e`, `e586c9a`) are disclosed in §0.1.
- **Compute Mode & Environment:** `CPU_ONLY_ZERO_GRADIENT`, Python `3.13.2`, Windows 11 (`10.0.26300`), single-threaded, `--scale 1.0`, `0` gradient calls, `0` GPU use
- **Confirmatory Seeds (`n = 7`):** `[43019, 43037, 43049, 43051, 43063, 43067, 43093]` | E1 fixture seed `43003` | excluded pilot seed `[43013]`
- **Official Tally (Archived Coded Criteria):** **`9 SUPPORTED / 1 NOT_SUPPORTED`** (`H4b` `NOT_SUPPORTED`); **`8 / 10`** under the frozen `1f17b55` evaluator (`H1a` also `NOT_SUPPORTED`, §0.1)
- **Official Tally (Strict Registered Text, per blind review):** **`6 SUPPORTED / 4 NOT_SUPPORTED`** (`H1a`, `H2a`, `H3a` for verification coverage or protocol; `H4b` empirically). `H3a` is borderline; a lenient reading gives `7/10`.
- **Confirmatory Run Wall Time:** `3,518.722 s` inner (`E1` `49.535 s`, `E2` `450.758 s`, `E3` `72.272 s`, `E4` `2,939.269 s`; wrapper `3,534.89 s`)
- **Independent Verifier (`fkc043/verify.py --require-clean`):** `PASS` (`792.181 s` inner / `794.67 s` wrapper, `tally=9/10`, `clean=True`, `replay=True` — live deterministic replay of `ENDO_CARRY_REVISE` seed `43019`; `nf_fallback=172`)
- **Historical Regressions (`fkc042`–`fkc036`, detached `git -c core.autocrlf=false archive` snapshots):** `7/7 PASS` (`418.51 s`, all `rc=0`, `live_sha_ok=True`, `OVERALL_HIST_OK=True`)
- **Archived Outputs (`fkc043/results/`):**
  - `run.zip` (`23,002,935 B`): `8a3463dcf81c9d58577d565683bf6bd0add9f6fc9b39f0cbbdb983ebecfc3143`
  - `summary.json` (`113,998 B`): `832552d1acfafb9c26fdb08d740614526da83c2a3f235742661ba4e37258b224`
- **Independent Blind Review (`blind-review-fkc043`):** **`PASS_WITH_DISCLOSURES`** (`0 CRITICAL / 3 MAJOR / 10 MINOR`). Full findings and Lead dispositions: `fkc043/REVIEW_RECORD.md`.

## 0. Mandatory Material Disclosures & Claim Boundaries

### 0.1 Execution history: four attempts, three cancelled; post-freeze commits

| Attempt | Code commit | Window (KST, 2026-12-09/10) | Outcome | Printed before stop |
| --- | --- | --- | --- | --- |
| 1 | `1f17b55` (Core v1.7.0 freeze) | `23:49:50`–`23:52:28` (cancelled) | Cancelled by Lead | **`[E1] H1a=NOT_SUPPORTED H1b=SUPPORTED`** (`154.64 s`) |
| 2 | `7aa4806` | `23:58:38`–`01:12` (`73 m 31 s`, cancelled) | Cancelled for runtime only | `E1` `H1a/H1b=SUPPORTED`; `E2/E3` seeds `43019` (`E2 3,853.44 s`), `43037`, `43049` |
| 3 | `1fab48e` | `01:24:39`–`04:26:57` (`182 m 18 s`, cancelled) | Cancelled for runtime only | `E1`–`E3` complete for all 7 seeds (all 7 coded verdicts `SUPPORTED`); `E4` seed `43019` arms `NO_FEEDBACK`, `ENDO_FRESH`, `ENDO_CARRY_RAW` |
| **4 (official)** | **`e586c9a`** | `04:28:24`–`05:47:32` | **Completed; archived** | Full run, strict verify, historical regressions |

- **Attempt 1 → `7aa4806` (evaluator change after an observed `NOT_SUPPORTED`):** Attempt 1 printed `H1a = NOT_SUPPORTED`. The cause was traced to the E1 state fingerprint `_op_fingerprint`, which serialized dictionaries with `json.dumps` without `sort_keys`, so two semantically identical states with different dictionary insertion order produced different bytes. `7aa4806` adds `sort_keys=True` in `fkc043/run.py:813` and `fkc043/verify.py:712` only; no Core code and no registered criterion changed. This is an evaluator change made **after** observing a `NOT_SUPPORTED` verdict, and the blind review classifies it as a **MAJOR protocol deviation** (`MAJ-1`, `REVIEW_RECORD.md`). The reviewer reproduced the failure at `1f17b55`: the only failing criterion was `checkpoint_roundtrip_bit_identical`, and the only differing field was `hit_counts` (`122` keys, identical keys and values, different order), because `checkpoint()` sorts the dictionary (`core.py:8049`), `from_checkpoint` keeps that order (`core.py:8154`), and the uninterrupted run keeps first-hit order (`core.py:4267`). The Core reads this dictionary only through `hit_map.get(ks)` (`core.py:6922`); restoring at P8 with reversed and shuffled orders of `online_law_hit_counts` and `online_law_hits_by_source` gave a final state at P12 identical to the uninterrupted run. No counterexample was found, but order-independence of every other Core dictionary was not proved. `run.py` and `verify.py` were changed together, so the verifier could not catch the change, and the `7aa4806` commit message does not mention the verdict flip. Under the frozen evaluator the coded tally is `8/10`; with the corrected evaluator it is `9/10`; the registered wording "bit-for-bit" is literally false for in-memory dictionary order.
- **Attempts 2 and 3 (runtime only):** Both were cancelled because projected wall time was far beyond the measured budget, not because of any observed result. Stack sampling (in-process frame snapshots for Attempt 2; read-only `py-spy` sampling of the live process for Attempt 3) located the cost in candidate-rule enumeration of the rewrite-rule index (`crit_pair` in Attempt 2; `lossless_backward_subsumption` at E4 period 24 with `n = 141,810` laws in Attempt 3, `99.9%` of samples).
- **`1fab48e` and `e586c9a` (performance-only, declared semantically equivalent):** `1fab48e` adds `_SpineRuleIndex`, a memoized bounded normalizer and a head-indexed `crit_pair` that preserves the exact `(i, j, path)` enumeration order. `e586c9a` replaces the `_SpineRuleIndex` candidate filter with a discrimination tree whose `cands(term)` returns, in ascending rule order, every rule whose left-hand side can structurally match `term` (a superset of true matches); every caller takes the first alive matching rule, so the selected rule is unchanged. Evidence of equivalence:
  - `e586c9a` on `6` captured real `lossless_backward_subsumption` inputs from `E2` seed `43019` (`n = 2,714`–`23,740`): identical survivor lists on `6/6`, `0` candidate-match mismatches over `≤ 60,000` sub-terms per input, `0` mismatches after `300` random `replace()` operations per input; speedups `3.6×`–`246×` (`163.69 s → 0.67 s` for `n = 23,740`).
  - Randomized differential test (`80,000` candidate queries, `1,200` subsumption calls, `40,000` normalizations; non-linear, bare-variable and variable-headed patterns): `0` mismatches.
  - `--scale 0.1` smoke at `e586c9a` vs `1fab48e` (and `1fab48e` vs `7aa4806`): `0` semantic differences across `summary.json` and every `run.zip` member (differences only in wall-clock fields, `cost_ledger_ast_lines` line offsets, code hashes, `git_head`, `dirty_files`, and the wall-clock-bearing `p16_checkpoint_sha256`).
  - Scale-1.0 cross-attempt identity: every value printed by Attempts 2, 3 and 4 for the same seed/arm is identical (all `E2/E3` lines for 7 seeds; `E4` `43019` `NO_FEEDBACK`/`ENDO_FRESH`/`ENDO_CARRY_RAW` `disc`, `p20`, `p24`, `vops`, `hits`, `der_rev`).
  - The blind reviewer independently fuzzed `283k` candidate-index checks, compared before/after outputs at small scale, re-ran E2/E3 at `e586c9a` (identical to the archive except timing, the P16 checkpoint hash and the three Horn fields of `MAJ-2`), and re-ran E4 `REVISE`/`YOKED` for seeds `43051`, `43063`, `43067`, `43093` at both `7aa4806` and `e586c9a` (all `15` digest fields identical); Attempt 2 matches the official run on `7/7` printed lines and Attempt 3 on `61/61`.
- `1fab48e` and `e586c9a` were authored **after** Attempts 2 and 3 had printed confirmatory E2/E3 outputs (MINOR `m43-1`); they change no output in any test above.
- Consequently, the code that produced the official archive is `e586c9a`, not the freeze commit `1f17b55`; all three later commits touch either evaluator serialization (`7aa4806`) or performance (`1fab48e`, `e586c9a`).

### 0.2 Pre-run registration amendment to E2 (`be0e952`)

After the lock `aff2420` and before any `--scale 1.0` execution, `E2_SINGLE_CYCLE_REVISION_AND_CROSS_FORM.json` was amended (`registration_status: PREREGISTERED_CONFIRMATORY_PRE_RUN_AMENDMENT`, original SHA-256 `a6cf1c78…` recorded in the file). Reason: `MODIFY_SR_TO_BAL` can make `AUTO_REVISE`'s balanced count exceed the `K_0` balanced pool, so exact per-pool matched sampling can be infeasible; the amendment defines total-cardinality-conserving spillover targets `(tr, tb)`. Disclosures:
- The amendment was triggered by the excluded pilot `43013` **and by a `--scale 0.1` smoke run on confirmatory seed `43019`** (`4 → 6` balanced). Confirmatory seeds were therefore not untouched at reduced scale before this amendment.
- Its commit time equals the freeze commit's (`23:49:41`, consecutive commits).
- The spillover is conservative toward `AUTO_REVISE` only when the balanced pool overflows; if the reducing pool overflowed, controls would receive fewer reducing laws (favoring `AUTO_REVISE` in `H3b`). `E3` uses the same controls but its registration was not amended.
- **Effect on the official run: none.** `strict_aff2420_per_pool_card_matched = True` on `7/7` seeds at `--scale 1.0`, i.e. the original per-pool targets were feasible everywhere and the spillover rule never activated.

### 0.3 `H2b` is supported by construction (circular measure)

`AUTO_REVISE` removes a law only after the same bounded entailment machinery has found it derivable from the laws that remain; `H2b` then measures how many sampled removed laws that machinery re-derives. A recovery rate near `1.0` (`[0.993, 1, 1, 1, 1, 1, 0.993]`) is therefore guaranteed by design, and the removed set also contains the original forms of modified laws and the dormant laws. The blind review (`MAJ-3`) decomposed the `1,050` sampled removed `AUTO_REVISE` laws: `728` were deleted only after the same bounded checker had derived them, `308` are original forms of modified laws (derivable from their new forms by construction), and `14` are dormant; `1,048/1,050` were re-derived, and the `2` exceptions (`43019` `DELETE_EQUIVALENT`, `43093` `MODIFY_SR_TO_SR`) were unestablished within budget. `H2b` shows that the revision's selection is **internally consistent** (no sampled removed law becomes unrecoverable under the bounded checker), whereas size-matched external pruning loses recoverability (`EXT_PRUNE_MATCHED_SIZE` mean `0.668`, `EXT_PRUNE_RANDOM_MATCHED` mean `0.339`). It is **not** evidence that knowledge is better preserved in a non-circular sense; the non-circular comparison is `H3b` (§0.6, §3).

### 0.4 `H4b` is `NOT_SUPPORTED` (primary negative finding)

Under continuous P1..P24 development, `ENDO_CARRY_REVISE` held fewer active carried laws than `ENDO_CARRY_RAW` on `6/7` seeds at both P20 and P24, but on seed `43049` it held **more** at both (`7,936` vs `7,810` at P20; `32,949` vs `22,923` at P24). The exact one-sided Wilcoxon test passes at P20 (`p = 0.015625`) and fails at P24 (`p = 0.078125`), so the registered conjunction is not met. Revision does not guarantee a smaller explicit knowledge base over continuous operation: because modified laws re-enter expansion as new parents, revision can amplify subsequent derivation (§0.5).

### 0.5 Revision amplifies downstream expansion and causes delete–re-derive churn

- **E2 next round:** starting from the revised state, one further expansion round produced more new minimal laws than from the unrevised state on `3/7` seeds, strongly on two (`43019`: `31,779` vs `16,614`; `43051`: `22,222` vs `4,999`; `43063`: `217` vs `200`) and fewer on `4/7`. Next-round verifier ops were higher on the two amplifying seeds (`43019`: `32.2 M` vs `20.5 M`; `43051`: `34.0 M` vs `6.6 M`) and lower on the other five.
- **E4 churn:** across the `42` revision cycles (`7` seeds × `6` refresh periods), the Core deleted `276,066` laws, modified `60,388`, maintained `144,728`, deactivated `773` and reactivated **`1`**; `31,288` previously deleted laws were later re-derived by expansion (per seed `[15,982, 7,120, 3,547, 931, 932, 1,234, 1,542]`, rising every cycle, e.g. `43019`: `[0, 7, 43, 342, 2,402, 13,188]`). The `rederived_after_delete` counter also includes base laws re-extracted from `PersistentEndoState`, so it over-states genuine reconstruction.
- **Cost:** total verifier ops including revision were higher for `REVISE` than `RAW` on `4/7` seeds (sums `578.4 M` vs `425.1 M`, `1.36×`; `REVISE > RAW` `p = 0.289`), and theory-plus-revision wall time was higher on `5/7` (`p = 0.078`). Revision did not reduce total cost.

### 0.6 Effect sizes and what revision did *not* change

- **`H3b` margins are small:** `AUTO_REVISE` explained more prospective P20 ground equations than `EXT_PRUNE_MATCHED_SIZE` on `7/7` seeds, but by `[6, 1, 1, 1, 2, 1, 1]` of `200` per seed (totals `461` vs `448` of `1,400`). Against the unpruned `RAW_ACCUMULATION` theory the difference is `[+6, 0, −1, +1, −1, +1, +1]` (`461` vs `454`): revision roughly halved the active theory (`17,910 → 8,326` laws, `53.5%` removed from the active set) without losing prospective explanatory power, but did not add any (`AR > RAW` `p = 0.27` per blind review). Only `15` vs `2` discordant equations separate `AUTO_REVISE` from `EXT_PRUNE_MATCHED_SIZE`; under any-strategy rewriting (up to `6` steps per side) the margins become `[6, 0, 1, 1, 3, 1, 1]` (`6/7` positive, one tie, `p = 1/64`), so `H3b` still passes, and `18` archived non-joins become joins for nearly the same equations in both theories.
- **`H2c` adds nothing beyond the sign count:** a one-sample Wilcoxon on non-negative counts gives `p = 1/128` whenever all `7` are positive, and the counts are dominated by the two seeds where `AUTO_REVISE`'s next round exploded (`43019`, `43051`). Only `52` of `46,379` modified-parent laws were already in `K_0`. `H2c` shows that revised laws are generative, not that they are useful.
- **Dormant buffer:** contributed nothing prospectively (`AUTO_REVISE_PLUS_DORMANT − AUTO_REVISE = 0` on `7/7`), and only `1` reactivation occurred in `42` online cycles.
- **Discovery yield unchanged:** `discovered_unique` for `REVISE` vs `RAW`, `YOKED`, `FRESH`, `NO_FEEDBACK`: all pairwise `p ≥ 0.109` (`4/7`–`5/7` wins).
- **Generality decreased:** the P24 multi-variable law share was lower under `REVISE` than under `RAW` (`7/7`, mean `0.025` vs `0.072`) and than under the size-yoked control (`7/7`, `p = 0.0078`); mean active law size also fell (`12.62` vs `14.67`). Generality is not a registered objective; this is reported descriptively.

### 0.7 Phase-2 budget and entailment modes

- Phase 2 examines at most `200` candidates per cycle; `191,698` law-cycle decisions in E4 (and `6,367` in E2) were deferred by budget and left active by default (`phase2_deferred_budget`). Most maintained laws were therefore not examined for entailment.
- E2/E3 audits ran `3_valued_with_cm`; E4 online cycles ran `2_valued_bounded_no_cm` (registered), producing `1,648` `MAINTAIN_NOT_PROVED_ENTAILED_2VAL` and `0` `NOT_ENTAILED_ESTABLISHED` labels. In 2-valued mode the Phase-3 action name `REACTIVATE_NOT_ENTAILED` means "not proved entailed". `UNESTABLISHED_WITHIN_BUDGET` dominates the E3 law audit (`138/275` for `AUTO_REVISE`; `ENTAILED_VERIFIED` `128`, `NOT_ENTAILED_ESTABLISHED` `9`).

### 0.8 Operational knowledge vs scientific archive

Deleted laws are physically removed from the four operational buffers (`0` deleted keys found in operational pools in E1, E2 and all `42` E4 cycles), dormant laws are kept separately, and the audit (`online_revision_audit`, decision logs, witnesses) is written but never read by the Core. The isolation is by convention, not by construction: the blind review found `31` term objects shared between audit records and live law buffers, so a write into the audit would change live state. The Core never writes to or reads from the audit after appending it (`online_revision_audit` is only appended at `core.py:4563` and saved/restored in checkpoints), and the E1 isolation probe clears the list rather than mutating its contents (`run.py:848-852`, whose comment says "wipe & mutate"). The E4 audit is large (`259,386,888` bytes of JSON across `7` seeds; `166.2 MB` for `43019`).

### 0.9 Source availability and provenance

- `CONTRAMAMBA_LONG_TERM_RESEARCH_PROGRAM_2026_10_16.md` and `RESEARCH_CONSTITUTION.md` referenced by the FKC-043 directive do not exist as standalone files in `repo/`; P08 (self-generated experience and self-revision) and P10 (preservation–revision balance) were taken from `docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md`.
- "Autonomous revision" means the Core executes, on its own acquired state, a revision policy designed by the research agent (`revise_knowledge_state`: `EXTERNAL_RESEARCH_AGENT`). The concrete maintain/delete/modify/deactivate/reactivate decisions and the modified law representations are `PROTOMIND_CORE_GENERATED`. The Core did not construct the revision rule itself. `EXT_PRUNE_*` and `ENDO_CARRY_YOKED_SIZE` are `EVALUATOR_ONLY_CONTROL`s; the yoked cap code lives inside the Core package and is read only in the `external_size_cap` branch.
- `VerifyCache` is not claimed to be tamper-resistant. `protomind_core/verifier.py` and `sk_engine.py` are byte-identical to FKC-042.

### 0.10 Additional reviewer disclosures

- **`MAJ-2` — `H2a` Horn-certificate check was empty:** `fkc043/run.py:1387-1389` reads `bounded_domain_records` and `conditional_horn_records`, but `revise`'s scoped output (`core.py:7502-7504`) uses the keys `bounded_domain` and `conditional_horn`. Consequently `0` of the `37` conditional Horn certificates (per seed `[5, 2, 8, 5, 6, 7, 4]`) were archived and `verify.py:1105` iterated over an empty list, so `scoped_horn_cert_failures_eq = 0` held vacuously. The blind reviewer re-ran full E2/E3 with the key names aliased: `37/37` certificates pass both `check_horn_cert_full` and `verify.py`'s `_check_horn`. The claim is true, but the official pipeline never checked it; strict `H2a` is `NOT_SUPPORTED` for this reason. The frozen code and archive are not modified retroactively.
- **Incomplete `MAJ-1 (FKC-042)` remediation:** `run.py` hard-codes three gated criteria (`ground_joinable_replay_failures_eq` at `run.py:1670`, `sample_indices_exact_all` at `:1776`, `pairwise_wilcoxon_matrix_exact` at `:2063`); `verify.py` computes all three, so the pipeline still fails safe.
- **Registered claims `verify.py` does not check:** the online-refresh eval probe (`run.py:826-846`; `verify.py:654-656` counts only offline calls); `iter_lift` chain and round-trip checks are shape-only (`verify.py:833-835`); `H3a` key leakage uses the run's own `raw_p16_gk_keys` (`verify.py:1169`) and cannot be recomputed because the P16 rep tree is not archived; modified-parent re-proof covers only laws in the final minimal set (`verify.py:1091`; `2,243` subsumed laws not re-proved); the pairwise matrix `mean_diff` is not compared (`verify.py:1405-1411`); the `42`-cycle count, scale and seeds are never asserted; `H3b` non-joins are never re-tested; `--skip-replay` would make the live-replay criterion rely on the run's own value. The reviewer closed the last four gaps independently (all `220` pairwise cells match including `mean_diff`; `35` runs, `42` cycles, scale `1.0`, registered seeds; all `17` `H3b` discordant equations re-checked). `verify.py` is independent of `run.py` but reuses `core.py`'s own countermodel, Horn-certificate, matching and rewriting functions.
- **`m42-8` partial:** some policy parameters remain hard-coded rather than registered (e.g. `top_k_refuted = 10` in E1, `CoreConfig` and refuted-list defaults at `core.py:2426`; "`0` REFUTED conjectures admitted" is checked only against the filtered `refuted_candidates_list()`).
- **Labels and diagnostics:** `REACTIVATE_NOT_ENTAILED` in 2-valued mode means "not proved entailed" (`core.py:7052`); `rederived_after_delete` includes base laws re-extracted from `PersistentEndoState`; `p16_checkpoint_sha256` contains wall-clock timings and is not reproducible; the yoked control code (`core.py:4568`) lives in the Core package without an `EVALUATOR_ONLY` label.
- **Resolved interim concerns:** `H4c`'s comparison with `FRESH` does not by itself separate revision from carrying, but `REVISE` also beats `RAW` and `YOKED` on derived-or-revised hits (`p = 1/128` each) and `RAW` on derived-only hits (`7/7`); P24 dormant counts (`21`–`81`) are far smaller than the `RAW − REVISE` gaps, so `H4b`'s P20 result is not produced by moving laws to dormant.
- **Wilcoxon arithmetic:** the reviewer's exact rational mid-rank implementation reproduces every gated `p`-value and all `220` E4 pairwise cells; `run.py`'s float-to-string path gives the same `p` in every cell.

## 1. Registered Hypotheses (`10`)

| ID | Study | Registered requirement (summary) | Official measurement | Strict text | Coded |
| --- | --- | --- | --- | --- | --- |
| `H1a` | E1 | Core v1.7.0 integrity, pinned primitives, `0` stale version strings, `0` `fkc*` imports, control battery, `VerifyCache`, `accounting_boundary` AST + live sweep, `m42-1/2/3/4/6/7/8` probes, write-only audit isolation, checkpoint round-trip | `version 1.7.0`; hashes OK; `32/32` controls; `8/8` AST sites, `9` live ledgers, `0` missing; all `m42` probes `True`; `write_only_audit_isolation_bit_identical` and `checkpoint_roundtrip_bit_identical` `True` (Attempt 1 printed `NOT_SUPPORTED` before `7aa4806`, §0.1); online-refresh eval probe absent from `verify.py` | **`NOT_SUPPORTED`** (`MAJ-1`, coverage) | `SUPPORTED` (`NOT_SUPPORTED` under frozen evaluator) |
| `H1b` | E1 | Fixture revision (seed `43003`, P12) in `3_valued_with_cm`: `0` SK allocs, `0` non-proved / K/S / deleted-key / mislabeled outputs, sequential witnesses replay, `revision_5key` conserved | All `0` / `True`; actions `DELETE_JOINABLE 442`, `DELETE_EQUIVALENT 242`, `DELETE_ENTAILED_SHORT 96`, `MODIFY_* 791`, `DEACTIVATE 97`, `MAINTAIN_UNESTABLISHED_3VAL 7` | `SUPPORTED` | `SUPPORTED` |
| `H2a` | E2 | Full integrity of single-cycle revision, loss audits, cross-form revision and next-round expansion across 7 seeds × 4 arms, independently verified | All `19` coded counters at `0` / `True`; `≥ 6` ledgers per seed; control cardinality matched (`7/7` strict per-pool); Horn-certificate check covered `0/37` certificates (key mismatch, `MAJ-2`; reviewer re-check `37/37` pass) | **`NOT_SUPPORTED`** (`MAJ-2`) | `SUPPORTED` |
| `H2b` | E2 | `AUTO_REVISE` recovery rate of sampled removed laws `>` both matched controls (`≥ 6/7`, `p < 0.05`) | `AR` `[0.993, 1, 1, 1, 1, 1, 0.993]` vs `SZ` mean `0.668`, `RN` mean `0.339`; `7/7`, `p = 0.0078125` each — **circular by construction (§0.3)** | `SUPPORTED` | `SUPPORTED` |
| `H2c` | E2 | `MAINTAIN`, `DELETE`, `MODIFY` all `> 0` on 7/7; modified laws are direct parents of `≥ 1` next-round minimal law (`≥ 6/7`, `p < 0.05`) | All three actions positive `7/7`; modified-parent laws in final minimal set `[24,989, 245, 60, 20,571, 29, 76, 409]` (`7/7`, `p = 0.0078125`; sign count only, §0.6) | `SUPPORTED` | `SUPPORTED` |
| `H3a` | E3 | Prospective P16→P20 integrity: tool-eid prefix, `0` raw key/edge leakage, sample reproducibility, re-proofs, trace replays, 3-valued law audit, ledgers | All counters `0` / `True`; `16,723` `ALL_EDGES_NEW`, `1,984` `OLD_EDGES_ONLY`, `0` `MIXED_EDGES`; key leakage checked against the run's own archived `raw_p16_gk_keys` (`verify.py:1169`), not recomputed from raw P16 edges | **`NOT_SUPPORTED`** (borderline, coverage) | `SUPPORTED` |
| `H3b` | E3 | `AUTO_REVISE` explains more new P20 ground equations than both matched controls (`≥ 6/7`, `p < 0.05`) | `AR` `[69, 82, 55, 58, 61, 73, 63]` vs `SZ` `[63, 81, 54, 57, 59, 72, 62]` and `RN` `[32, 31, 11, 23, 29, 14, 40]`; `7/7`, `p = 0.0078125` each (small margins vs `SZ`, §0.6) | `SUPPORTED` | `SUPPORTED` |
| `H4a` | E4 | Full integrity of `35` 24-period runs and `42` revision cycles, pairwise Wilcoxon matrix, ledgers, live replay of `43019` | All `16` criteria `0` / `True`; `≥ 11` ledgers per seed; `nf_equiv_fallback = 172` (all passed); live replay exact (`verify.py` skips `mean_diff`; reviewer confirmed all `220` cells) | `SUPPORTED` | `SUPPORTED` |
| `H4b` | E4 | `REVISE` holds fewer active carried laws than `RAW` at P20 **and** P24 (`≥ 6/7`, `p < 0.05` each) | P20 `6/7`, `p = 0.015625`; **P24 `6/7`, `p = 0.078125`** (`43049` opposite) | `NOT_SUPPORTED` | **`NOT_SUPPORTED`** |
| `H4c` | E4 | `REVISE` has more derived-or-revised law trace hits than `FRESH` (`≥ 6/7`, `p < 0.05`) | `[1,025, 570, 718, 231, 183, 168, 267]` vs `[141, 135, 103, 67, 54, 112, 81]`; `7/7`, `p = 0.0078125` | `SUPPORTED` | `SUPPORTED` |

## 2. E1 — Core v1.7.0 Integrity and Remediations

- `H1a` battery (`fixture seed 43003`): `version_eq = 1.7.0`; `sk_engine` `4782b826…` and `verifier` `362b75c3…` unchanged; `0` stale version references; `0` `fkc*` imports; verifier lazy-import isolation; `32/32` control battery; strict `VerifyCache` `INVALID_EVIDENCE`; `0` theory `eval_demand` calls; `8` `cost_ledger` AST sites with `0` missing and `9` live ledgers with `0` missing, empty-structure negative control rejected (`m42-6`); `m42-1` exact `(fi, ai)` pair and post-`_apply_ids` increment plus budget-exhaust no-increment; `m42-2` derivation DAG `2,414` proved (`375` subsumed) with `0` missing parents; `m42-3` raw `app_cache` 3-way classification; `m42-4/m42-7` 3-way entailment with real `lemma_db`; `m42-7` full lineage round-trip; mutual-entailment sequential keeps one.
- `H1b` fixture revision: summary `maintain 601`, `delete 780`, `modify 791`, `deactivate 97`, `reactivate 0`, `phase2_deferred_budget 1,162`; tool-dependency audit `24/24` tools referenced; ground partition `1,450/3,915` joinable (`37.0%`).

## 3. E2/E3 — Single-Cycle Revision from a Common P16 State and Prospective Development

| Seed | `K_0` (red, bal) | `AUTO_REVISE` active (red, bal) | Dormant | Revision wall (s) | Next-round new minimal laws `RAW` / `AR` |
| --- | --- | --- | ---: | ---: | --- |
| `43019` | `(6,858, 2,900)` | `(3,756, 818)` | `59` | `11.09` | `16,614` / `31,779` |
| `43037` | `(1,596, 152)` | `(740, 102)` | `49` | `2.44` | `1,772` / `636` |
| `43049` | `(738, 72)` | `(239, 25)` | `7` | `16.25` | `779` / `336` |
| `43051` | `(2,085, 728)` | `(1,110, 327)` | `22` | `4.55` | `4,999` / `22,222` |
| `43063` | `(610, 55)` | `(277, 30)` | `16` | `5.55` | `200` / `217` |
| `43067` | `(863, 60)` | `(279, 30)` | `14` | `5.80` | `443` / `292` |
| `43093` | `(1,000, 193)` | `(519, 74)` | `84` | `4.12` | `1,739` / `1,024` |

- **Decisions (7 seeds):** `maintain 4,445`, `delete 9,333` (`DELETE_JOINABLE 3,653`, `DELETE_EQUIVALENT 4,449`, `DELETE_ENTAILED_SHORT 1,231`), `modify 4,702` (`SR→SR 2,487`, `SR→BAL 695`, `BAL→SR 1,233`, `BAL→BAL 287`), `deactivate 251`, `reactivate 0`, `MAINTAIN_UNESTABLISHED_3VAL 591`, `phase2_deferred_budget 6,367`.
- **Loss audit (`H2b`, 3-valued):** `NOT_ENTAILED_ESTABLISHED` countermodel rate `0` for `AR` on all seeds vs `> 0` for `SZ` on `1/7` and `RN` on `4/7` (`SZ > AR` `p = 0.5`, `RN > AR` `p = 0.0625`).
- **Ground explanation at P16:** Tier-1 ground equations joinable under each arm's active reducing laws: `AR` ≥ `RAW` on `6/7` seeds (`[3,860, 3,545, 1,970, 2,731, 2,477, 1,883, 2,074]` vs `[3,686, 3,514, 1,946, 2,662, 2,474, 1,880, 2,164]`) despite about half the laws.
- **Cross-form (refuted-to-scoped) revision:** per seed `[bounded-domain, image-guarded universal, conditional Horn]` = `[20, 11, 5]`, `[20, 10, 2]`, `[20, 5, 8]`, `[20, 8, 5]`, `[20, 5, 6]`, `[20, 6, 7]`, `[20, 9, 4]` (totals `140`, `54`, `37`), all certificates verified.
- **E3 prospective (`200` sampled `ALL_EDGES_NEW` P20 ground equations per seed, `1,400` total):** joined by `BASE_ONLY` `429`, `RAW` `454`, `AUTO_REVISE` `461`, `AUTO_REVISE + DORMANT` `461`, `EXT_PRUNE_MATCHED_SIZE` `448`, `EXT_PRUNE_RANDOM_MATCHED` `180`. 3-valued law audit (`275` sampled P20 laws): `AR` `128 / 9 / 138` (entailed / not entailed / unestablished), `RAW` `122 / 9 / 144`, `SZ` `119 / 9 / 147`, `RN` `56 / 25 / 194`, `BASE_ONLY` `70 / 14 / 191`.

## 4. E4 — Continuous Construction–Revision Cycles (P1..P24, 35 runs)

| Metric (mean over 7 seeds) | `NO_FEEDBACK` | `ENDO_FRESH` | `ENDO_CARRY_RAW` | `ENDO_CARRY_REVISE` | `ENDO_CARRY_YOKED_SIZE` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `discovered_unique` | `4,058.4` | `4,145.9` | `4,119.3` | `4,283.3` | `4,130.1` |
| P24 active carried laws | `0` | `0` | `26,215.7` | `19,245.4` | `17,619.6` |
| `online_law_hits` | `0` | `1,243.4` | `1,304.6` | **`1,649.6`** | `1,250.9` |
| derived-or-revised trace hits | `0` | `99.0` | `196.7` | **`451.7`** | `183.4` |
| total verifier ops incl. revision | `0` | `5.48 M` | `60.72 M` | `82.62 M` | `53.34 M` |
| P24 mean active law size | — | `11.15` | `14.67` | `12.62` | `13.22` |
| P24 multi-variable law share | — | `0.051` | `0.072` | `0.025` | `0.050` |

- **Reuse is the clearest non-circular gain:** `REVISE` exceeded the size-yoked control (`ENDO_CARRY_YOKED_SIZE`, same active counts at every refresh, smallest-first retention) in `online_law_hits` (`7/7`, `p = 0.0078`, mean `+398.7`), derived-or-revised trace hits (`7/7`, `p = 0.0078`, `+268.3`) and `online_law_evals_saved` (`7/7`, `p = 0.0078`, `+257.6`); it also exceeded `RAW` in both hit measures (`7/7`, `p = 0.0078`). Because the yoked control matches active cardinality, this advantage is attributable to *which* laws revision keeps and how it rewrites them, not to the count. `H4c` itself compares `REVISE` with `FRESH` and therefore does not separate revision from carrying (`RAW > FRESH` also `7/7`, `p = 0.0078`).
- **Active-law control is partial (`H4b`):** see §0.4.
- **Discovery yield:** unchanged within resolution (§0.6). Late/early discovery saturation ratio for `REVISE`: `[0.810, 0.692, 0.839, 0.614, 0.579, 0.531, 0.589]`.
- **Integrity (`H4a`):** `0` dangling/cyclic DAG errors, `0` allocation overshoots, `0` non-proved or K/S snapshot laws, `0` deleted keys in operational pools, `0` mislabeled theorems, `0` sequential witness or final-state failures, `0` modified-law re-proof failures, `0` snapshot 5-key mismatches, `0` trace replay/normal-form failures (`172` traces used the `verify_open_equiv_db` fallback, all passed), `0` yoked cap violations, exact pairwise matrix, live replay of `43019` exact.

## 5. Interpretation for Future Knowledge Construction

1. **What the Core can now do:** it reconsiders its own acquired equational knowledge every refresh period and physically removes, rewrites, deactivates or keeps laws with replayable proofs for every decision. Proven theorems are never mislabeled, and the operational state stays separate from the scientific record.
2. **What revision buys:** a smaller active theory with the same prospective explanatory power (E3) and markedly higher reuse of derived and revised laws than both unrevised carrying and a size-matched control (E4). This is an improvement in how acquired knowledge is *used*, not in how much new knowledge is *discovered*.
3. **What it does not buy (falsified or not shown):** a guaranteed reduction of the explicit knowledge base over continuous operation (`H4b` failed on P24), lower total cost, higher discovery yield, or more general laws. Revision feeds rewritten laws back into expansion, which can amplify derivation and produces delete–re-derive churn; the dormant mechanism was almost unused.
4. **Mechanism limits worth carrying forward:** the Phase-2 budget leaves most laws unexamined; deletion is followed by re-derivation of the same laws; the revision policy is designed by the research agent, so autonomy here is the autonomous application of a fixed rule, not the construction of the rule.

## 6. Next Research Directions (not authorized, recorded for planning)

- Make revision aware of re-derivation (avoid deleting what the next expansion recreates) and measure whether churn and the `43049`-type growth disappear.
- Replace the fixed Phase-2 candidate budget with an evidence-driven schedule and report coverage.
- Separate the effects of revision and carrying with a `REVISE` vs `YOKED` primary test registered in advance.
- Address the reviewer's verification-coverage findings (§0.10) in `verify.py` before further confirmatory phases.
