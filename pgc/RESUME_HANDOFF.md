# PGC | Resume handoff

## INQ-001 inquiry-strategy transfer (design stage; nothing registered)

- Branch `research/protomind-inq-001-inquiry-transfer` (from PGC-006 `097d22b`). Owner direction 2026-12-17: does an inquiry strategy the Core learns from its own experience work on new problems better than same-cost fixed and random policies, and is corrected knowledge reused; researcher gives only base rules and the action/observation interface.
- Implemented: probe logging in `pgc/core.py` (`probe` events: top candidates, sizes, passed counts, predictions, observation, survivors, lead after, split at choice time; `probe_plan` events per period: every open phenomenon's split and the chosen order). Logging reads only computed values, so it adds no allocs; it does add CPU time and record size. Behaviour identity is shown only for the tested conditions: small-budget full, probe_random, full_control, split_a_control (seed 4245) equal the pre-change code `097d22b` except the new events and CPU; full-budget `full_keep` 9601 and 9602 equal the PGC-004 records (`pgc/results/inq001_smoke/`, made before `probe_plan` and the size/passed fields were added). Tests: `ProbeLogTests`; the PGC-001 reference test strips the new event types.
- Owner evaluation of stage 0 and v3 (2026-12-17): stage 0 is logging progress only; learning and transfer are untested; 15/36 lead losses do not mean better discovery. v3's eliminated mass rewards refuting wrong candidates and counts uncomputable (None) candidates as progress, which is not finding answers. Separate refuted from uncomputable; keep eliminated mass intermediate; primary result = explanations that predict not-yet-seen inputs at equal total cost, with false establishments and undecided. Re-review the design before building a new world; fix compute carry-over and last-period accounting; fix the target grammar and identifiability/floor/ceiling criteria before results; a success reads only as "an experience-calibrated question score was useful in the new context".
- Design `pgc/DESIGN_INQ001_KO.md` v5: top candidates split into survived / refuted (wrong numeral or non-numeral result) / uncomputable (limit), logged as `top_unresolved` via `Core.unresolved` (memo reads only); learned linear question score V_θ predicts refuted mass ρ (intermediate); arms transfer-learned, no-learning (V_θ₀ = expected refuted mass G_MDL under q ∝ 2^−size_now on the top 6), fixed, random (reference); primary C (established and correct on every not-yet-seen evaluation input) with F, E (unjudged), U and a reading rule on F and F + E; shared cost rule plus registered tolerances (alloc overshoot ≤ 0.1 %, observations ≤ 5 %), no equal-cost superiority claim on a breach. Independent review: v4 FAIL; v5 recheck passed the definitions, proposition 1, cost and result rules.
- Target family: v4's `ifz` (succ + if-zero) was degenerate and is dropped. v5's pre-specified T1 `ifz_arith` (succ, add, mul, if-zero; wider domains) failed both evaluator-side criteria before any Core run, by the reviewer's computation (mean teaching dimension 2.17–2.33 < 3; 5.7 % of phenomena ≤ 16 SK leaves < 50 %; not yet recomputed with a repository implementation). Lemma: non-negative-coefficient polynomials are either zero everywhere or positive everywhere on x ≥ 1, so zero tests over succ/add/mul only branch at x = 0 (or y = 0). By the design's own rule, no new world is built and the replacement grammar goes to owner review. Open: periodic functions by Church iteration (x g c) or predecessor/monus could branch at x ≥ 1; criterion 2 ignores library growth and should first be checked on `flat`, where the Core identifies most phenomena.
- Stage-0 description (2 hier worlds, fixed policy): 192 probes, question 19 %, risky 22 %, spot check 59 %; question probes removed the lead in 15/36; 23 phenomena had a probe-induced lead loss, 19 later established and promoted, 9 of those atoms used in other explanations. The question-tier score touches about one probe in five in this setting.
- CPU stage 0 ≈ 1.4 CPU-h (smoke 2,645 s measured; tests and identity runs ≈ 2,400 s estimated; reviewer probes unmeasured). Stages 1–3 not started; stage-3 budget (≈ 15 CPU-h estimate) to be registered with owner awareness.

## PGC-006 lineage feasibility (exploratory, complete; no confirmatory run)

- Question: can parent atoms at the fork (end of period 2) be grouped into disjoint lineage units (a parent atom with all acquired first-construction descendants) and split into two matched halves with targets? Requested by the owner reviewer before any further worlds. Rules fixed in `pgc/design_lineage.py` before any world was examined (merge / exclude rules; PGC-005 eight imbalances ≤ 0.35 over the withdrawn closure atoms; variant with equal withdrawn atom counts; usable = both halves ≥ 2 targets; practicable = ≥ 2/3 of worlds usable and mean targets ≥ 6).
- Data: fork states of 22 worlds (9601–9610, 9351, 9352, 9801–9810) in `pgc/results/pgc006_design/` (`pgc/design_split.py` now also writes `acquired_meta` and `candidates_built_on_acquired`; the 12 earlier design worlds reproduce `pgc/results/pgc005_design/` in every field). Output `pgc/results/pgc006_feasibility.json`.
- Result: not practicable. Usable worlds merge 3/22 (9601, 9604, 9805), merge with equal counts 2/22, exclude 2/22, exclude with equal counts 1/22. The largest merged lineage unit holds ≥ half of the acquired atoms in 16 of 22 worlds (median 67 %); usable worlds are shallow-lineage worlds. Independent recomputation from the rule text (`pgc006-feasibility-check`): 0 discrepancies; P2: float comparison with the 0.35 tolerance can reject exactly 0.35 (no case in these data). Report `pgc/RESULTS_PGC006_FEASIBILITY_KO.md`.
- PGC-005 boundary check for that P2: fork states of 9701–9710 recomputed (`pgc/results/pgc005_fork_states/`); `pgc/check_split_exact.py` re-chooses the registered split in exact rationals: no assignment exactly at 0.35, chosen split equals the record and recomputed parent links equal the record in 10/10 worlds. PGC-005 is unaffected.
- Decision: the lineage specificity experiment is not pursued (owner advice: return to the main question if no clean lineage contrast). Other fork times were not examined.
- CPU: PGC-006 exploratory budget 1.5 CPU-h; used fork states 2,720 s (Core record) + analysis and reviewer seconds ≈ 0.76 CPU-h. PGC-005 ledger adds 1,187 s for the boundary check fork states (≈ 12.2 CPU-h of 14, reviewer probes ≤ 0.5 CPU-h unmeasured).
- Next direction (owner reviewer, 2026-12-17), not registered: whether an inquiry strategy the Core learns from its own experience works on new problems. Researcher specifies only base rules and the action/observation interface (no targets, answers or stepping stones). Order: record where the Core's own hypotheses predict differently, test there, check revision; carry the strategy to a new context and compare with same-cost fixed and random policies on hypothesis discrimination; check that corrected knowledge is used in later construction. Observation scarcity is a test condition, not the goal. Policy effects need prospective equal-budget comparisons; truncating or reordering stored logs cannot show what a different-budget Core would have chosen (an earlier version of this bullet proposed that and is withdrawn). Present PGC Core: hypotheses by size-ordered enumeration and screening; probes by the human-specified, state-dependent `choose_probes` rule (`pgc/core.py:379`), 8 per period; the strategy is not learned. PGC-001: random probe inputs, no observed difference in correct identifications (3–3–4, p = 0.77) and more false establishments (7–3–0, p = 0.008); not equivalence; "observations were plentiful" is a hypothesis. All world families (`flat`, `hier`, `hier_ablate`) share one grammar and domain, so a new context for transfer needs a new family.

## PGC-005 (complete)

- State: registration `b344845` pushed before any confirmatory lifetime. Confirmatory run complete (40/40, exit 0, 106 min wall). Registered analysis `pgc/results/pgc005_analysis.json`: primary I 6–3–1, mean +1.3, one-sided p = 32/1024; mean and p conditions met, ≥ 7 wins not met, so reading 4 "specificity not shown" (insufficient evidence, not equivalence). Report `pgc/RESULTS_PGC005_KO.md`.
- Independent result audit (`pgc005-result-audit`): 0 mismatches on recomputation from the 40 raw files; no P1/P2; fork reconstructions of 9706, 9708, 9710 confirm the registered optimum split. P3: secondary `dropped_candidates` counts (phenomenon, candidate) pairs, not distinct hypotheses; `own_descendants_retained` includes post-fork atoms built on retained descendants; control use counts direct leaves only (one indirect use). Key caveat: first-construction lineage crosses the halves (7 B atoms descend from A, 14 A atoms from B; 9705: 5 of 6 A atoms descend from B), so the other half is not a lineage-clean non-parent control.
- Post-hoc (not tests): 44 of 94 targets unidentified in both control arms; of 25 discordant targets 19 favour own-parents-kept; 28 of 31 targets identified without own parents used other or kept parent atoms, 16 used descendants of the withdrawn atoms; remove − control +0.8 / +0.7 (4–6–0 each), same direction as PGC-004; 9703 and 9708 carry 8 of 13 of sum I.
- CPU ledger PGC-005 final: design 1,577 s, smoke 2,632 s, confirmatory 35,924 s, audit probes 351 s measured; tests and checks ≈ 2,400 s estimated; ≈ 11.9 CPU-h of 14; pre-registration reviewer probes unmeasured (≤ 0.5 CPU-h instructed).
- Preserved: GitHub `research/protomind-pgc-005-specificity-split` at `95e3b38` (ls-remote verified); Drive `ProtoMind-Archive/PGC-005-specificity-split/` (bundle `c32c106..95e3b38`, results zip with confirmatory, smoke and design files, 3 documents, 307-line `SHA256SUMS`); Drive API anchor `PGC-005_FINAL_95e3b38_SHA256SUMS.txt` (id `1vJJg2EbqLae80MVs94H9oUo9MxEzSJtV`, read back identical). Independent restore: a fresh GitHub clone and the Drive-synced bundle both resolve to `95e3b38`; all 302 tracked files match `SHA256SUMS` after CRLF → LF normalisation; the Drive zip (55 entries) and folder files match. Individual Drive files were not downloaded back through the API.
- Candidate next question, not registered: lineage-closed specificity, i.e. withdraw each parent atom with its acquired first-construction descendants as one unit and form the halves from disjoint closures, with a design-data feasibility check on the existing `pgc/results/pgc005_design/` fork states before any new lifetime.

## PGC-005 (registration record)

- Question and rules: `pgc/registry/PREREGISTRATION_PGC005.md`; registered by the commit that adds that file on branch `research/protomind-pgc-005-specificity-split`. After a shared history to the end of period 2, the acquired parent atoms are split into matched halves A and B (`pgc/evaluate.py` `parent_split`: eight imbalance measures, tolerance 0.35, most targets); four arms withdraw A or B, with size-matched controls or without. Seeds 9701–9710, 40 lifetimes. Single primary I = [B(T_A) − A(T_A)] − [B(T_B) − A(T_B)] on the control arms. Commands in §11.
- Design data: `pgc/results/pgc005_design/` (`pgc/design_split.py`, seeds 9601–9610, 9351, 9352). Smoke: `pgc/results/pgc005_smoke/` (seed 9351, control arms).
- Code review: one round with 2 P2 (secondary "unscored" definition, missing end-to-end and hand-derived tests), both fixed.
- CPU ledger PGC-005 (cap 14 CPU-h incl. 0.75 reviewer reserve): design data 1,577 s and smoke 2,632 s measured; tests, identity checks, exploratory split computations ≈ 2,400 s (estimate).
- PGC-004 report narrowed on the owner reviewer's evaluation (`c32c106`): bundle of atom + pre-built hypotheses; usage is not necessity; controls not assumed harmless; post-hoc matching is supporting evidence. Drive keeps the original and a corrected copy.

## PGC-004 (complete, `c32c106`)

- Question and rules: `pgc/registry/PREREGISTRATION_PGC004.md`; registered by the commit that adds that file on branch `research/protomind-pgc-004-parent-atom-withdrawal`. One shared history to the end of period 2, then three arms: `full_keep` (unchanged), `full_control` (parent atoms of open derived phenomena withdrawn, hypotheses built on them dropped, size-matched controls added), `full_remove` (withdrawn without controls). Seeds 9601–9610, 30 lifetimes; single primary contrast keep − control on eligible phenomena identified. Commands in §11.
- Code review: FAIL then PASS (2 P1, 2 P2, 1 P3 fixed with regression tests; the screened-lockout test fails on a copy with the defect restored). A full-budget smoke started on the defective code was cancelled; its two finished files are kept in `pgc/results/pgc004_smoke_prefix_defective/`. Smoke on the fixed code: `pgc/results/pgc004_smoke/` (seed 9352).
- CPU ledger PGC-004 (cap 9 CPU-h): defective smoke 1,355 s measured + ≈ 700 s unfinished (estimate); fixed smoke 2,039 s measured; tests, equivalence check, small runs and design data ≈ 1,000 s (estimate); confirmatory 30 lifetimes 26,381 s measured (80 min wall, 6 workers). Total measured + estimated ≈ 8.74 CPU-h; reviewer probes not measured (instructed caps sum to ≈ 0.67 CPU-h), so the registered cap may have been exceeded; no further PGC-004 runs.
- State: registration committed and pushed as `5d4349e`. Confirmatory run complete (30/30, exit 0). Registered analysis `pgc/results/pgc004_analysis.json`: primary keep − control supported (9–1–0, +3.2, p = 2/1024), reading 3. Report `pgc/RESULTS_PGC004_KO.md`. Post-hoc: unchanged at matched Core CPU and matched candidates visited; non-eligible phenomena also lost +3.0 (17 graph descendants of withdrawn parents, 10 unrelated, 3 established at fork), so parent-to-child specificity is not tested. Independent result audit: 0 discrepancies, no P1/P2; P3 specificity caveat stated in the report; all 30 keep-only non-eligible identifications used a parent atom (28) or a parent-atom descendant (2).
- Preserved: GitHub `research/protomind-pgc-004-parent-atom-withdrawal` at `f577ced` (ls-remote verified); Drive `ProtoMind-Archive/PGC-004-parent-atom-withdrawal/` (bundle `f0ed592..f577ced`, results zip with confirmatory, smoke and cancelled-smoke files, 3 documents, 248-line `SHA256SUMS`); Drive API anchor `PGC-004_FINAL_f577ced_SHA256SUMS.txt` (id `11TUnqElcSe90zEMqdwr-NKzWu1gQo3Cw`, read back identical). Independent restore: a fresh GitHub clone and the Drive-synced bundle both resolve to `f577ced`; all 243 tracked files match `SHA256SUMS` after CRLF → LF normalisation; the Drive zip (37 entries) and folder files match. Individual Drive files were not downloaded back through the API.
- Candidate next question, not registered: specificity, i.e. withdrawing parent atoms vs withdrawing the same number of other acquired atoms (not parents of open derived phenomena), both with size-matched controls, contrast on the eligible phenomena.

## PGC-003 (complete, `f0ed592`)

- Question and rules: `pgc/registry/PREREGISTRATION_PGC003.md`; registered by the commit that adds that file. 2 × 2 size order: `full`, `gen1` × `hier`, `hier_ablate` (first derived rung replaced by fillers), seeds 9501–9510, 40 lifetimes; commands in §10 of the registration. Each lifetime file is written atomically and skipped if present, so rerunning a command resumes.
- Why not the owner reviewer's penalty-relaxation 2 × 2: PGC-002 post-hoc diagnostics (`pgc/diagnose_pgc002.py`) showed the audited starved atoms were mostly old unused atoms, which an exposure correction makes more expensive, and no usage-based code beat the uniform code on size-order trees.
- CPU ledger PGC-003 (cap 12 CPU-h): smoke 473 s measured + ≈ 120 s deleted first smoke (estimate); post-hoc diagnostics ≈ 60 s (estimate); confirmatory 40 lifetimes 37,497 s measured (sum of `cost.total_cpu_sec`, 123 min wall, 6 workers). Total ≈ 10.6 CPU-h.
- State: registration committed and pushed as `bc64d28` (code review PASS after one fix round: 2 P2, 2 P3). Confirmatory run complete (40/40, exit 0). Registered analysis `pgc/results/pgc003_analysis.json`: H3 supported (8–1–1, +0.8, p = 0.049); H2 not supported under Holm (7–2–1, +1.3, p = 0.035 > 0.025); H1 not supported (7–1–2, +0.6, p = 0.20); reading 5. Report `pgc/RESULTS_PGC003_KO.md`. Independent result audit (recomputation without project analysis code, world regeneration): 0 discrepancies, no P1/P2; P3 reporting gaps stated in the report.
- Preserved: GitHub `research/protomind-pgc-003-stepping-stones` at `a288b3a` (ls-remote verified); Drive `ProtoMind-Archive/PGC-003-stepping-stones/` (bundle `bb855ee..a288b3a`, results zip, 4 documents, 209-line `SHA256SUMS`); Drive API anchor `PGC-003_FINAL_a288b3a_SHA256SUMS.txt` (id `1rja-RCRmCIJ2_1K_mNrwwx0VNt5wmSZ3`, read back identical). Independent restore: a fresh GitHub clone and the Drive-synced bundle both resolve to `a288b3a`; all 203 tracked files match `SHA256SUMS`, and the Drive zip and folder files match byte for byte. Line-ending caveat for every PGC `SHA256SUMS`: hashes are of the lab working tree; a Windows clone with `core.autocrlf=true` checks text files out as CRLF, so `.md`/`.py` files match only after CRLF → LF normalisation (git content identical).
- Open problems found: (a) fillers are underived but can still be useful material (9507), so the ablation removes true parents, not all useful intermediate knowledge; (b) depth-1 explanations can be first-generation (9508), so the ablation also affects gen1; (c) the branching cost of a large library recurs (9507: full reached size 4, gen1 size 6). Candidate next questions, not registered: a cleaner manipulation that separates "knowledge of parents" from "any reusable intermediate"; more seeds for an interaction of about +0.6; held-out grammars remain a separate later test.

## PGC-002 (complete, `bb855ee`)

- Branch `research/protomind-pgc-002-knowledge-shaped-search`, from PGC-001 final `a02139e`. Question and rules: `pgc/registry/PREREGISTRATION_PGC002.md`; registered by the commit that adds that file (code review PASS after one fix round: 1 P2, 2 P3 fixed with regression tests).
- 2 × 2: `full`, `gen1` (size order) and `full_contrib`, `gen1_contrib` (contribution order), hier world family, confirmatory seeds 9401–9410, 40 lifetimes. Run: `python -m pgc.run --seeds 9401-9410 --conds full,gen1,full_contrib,gen1_contrib --family hier --out pgc/results/pgc002_confirmatory --workers 6`; analysis: `python -m pgc.analyze_order pgc/results/pgc002_confirmatory --save pgc/results/pgc002_confirmatory_analysis.json`. Each lifetime file is written atomically and skipped if present, so rerunning the same command resumes.
- Calibration (non-voting, `gen1` only): seeds 9351, 9352 in `pgc/results/pgc002_calibration/`.
- Not part of PGC-002: atom deletion/consolidation (separate later experiment); held-out grammar or other representations (needed before any claim beyond the Church arithmetic family).
- Owner review of PGC-001 (2026-12-16), recorded in `pgc/REASSESSMENT_KO.md` §6 with the audit-scope correction (FKC work after 160, reported by the owner up to at least FKC-175, was not available and not audited).
- CPU ledger PGC-002 (cap 15 CPU-h): calibration 1,901 s measured; unit tests and review probes ≈ 900 s estimate; confirmatory 40 lifetimes 34,341 s measured (sum of `cost.total_cpu_sec`, 100 min wall, 6 workers). Total ≈ 10.3 CPU-h.
- State: confirmatory run complete (40/40, exit 0, code at `78ab768` unchanged). Registered analysis in `pgc/results/pgc002_confirmatory_analysis.json`: H2 supported (8–1–1, +3.3, p = 0.0078); H1, H3, H4, R not supported; registered reading 5 (no registered pattern). Report: `pgc/RESULTS_PGC002_KO.md`. Independent result audit (recomputation from raw files without project analysis code): 0 discrepancies, no P1; P2 observation counts differ across conditions in 4/10 worlds (registration §6 wording), P3 `order_cpu_sec` below the Windows timer tick; both stated in the report.
- Open problem found: contribution order starves atoms not yet used in established trees (leaf cost 26–32 vs 10–16), so phenomena needing them get no candidate (9408, 9401, 9409). Candidate next question, not yet registered: does the value of higher-generation knowledge depend on search order once this starvation is removed, and is the hier-family gain (R +1.7, H2 +3.3) a world-structure effect? Atom deletion and held-out grammars remain separate later experiments.

# PGC-001 | Resume handoff

## Where things are

- Lab repository: `C:\Users\Home1\PROTOMIND_FKC_LAB\repo`, branch `research/protomind-pgc-001-grounded-compounding`, rooted on FKC-160 final `59e92e3` (restored from the Drive bundle chain 129→160 on top of GitHub `research/protomind-fkc-128-two-input-constructions`, partial clone `--filter=blob:none`). Sparse checkout; add paths with `git sparse-checkout add`.
- Registration v1 `0cacd99` (retired, seeds 9101–9110 never analysed); registration v2 `e30c485` (seeds 9201–9210). Results commit `3726505` (all lifetimes and the v2 analysis); the next commit revises the result documents after the independent results audit and is the branch head that is preserved. The SHA256 manifest of the preserved files is `SHA256SUMS.txt` in the Drive folder, mirrored through the Drive API as `PGC-001_FINAL_<head>_SHA256SUMS.txt` at the Drive root.
- GitHub `9terry-student/ProtoMind-Growth` is **public**. On the owner's instruction (2026-12-16) each PGC stage is pushed there on its own branch: PGC-001 is `research/protomind-pgc-001-grounded-compounding` at `a02139e` (verified with `git ls-remote`); that push also made the FKC-129–160 ancestor commits reachable on GitHub. Drive preservation continues in parallel: `ProtoMind-Archive/PGC-001-grounded-compounding/` (Git bundle relative to `59e92e3`, results, documents, `SHA256SUMS.txt`).
- Stable legacy Core `protomind_core` v1.9.0 is untouched; PGC imports its `sk_engine` reducer and `verifier.db_normalize`.

## Reproduce

```
python -m unittest pgc.tests.test_pgc
python -m pgc.run --seeds 9201-9210 --out <dir> --workers 6 --periods 12 --allocs-per-period 25000000 --probes-per-period 8
python -m pgc.analyze <dir> --save <summary.json>
```

Each (world, condition) writes one JSON and is skipped if present, so an interrupted batch resumes. Yoked conditions (`intrinsic`, `random`) read the same world's `full` file and therefore run after it.

## State

| Item | Status |
|---|---|
| Pilot 9001, 9002 (v1 code, eval-count budget) | completed, non-voting, `results/pilot/` |
| Engineering smoke 9003 (v1 code), 9004 ×3 (two with the provenance mask bug, one fixed) | completed, non-voting, `results/engineering_smoke*` |
| Confirmatory v1, seeds 9101–9110 | cancelled after 13.5 min on review findings; 2 lifetime files kept unopened in `results/confirmatory_v1_aborted_unopened/`; seeds retired |
| Confirmatory v2, seeds 9201–9210, 6 conditions | completed 60/60; verdicts in `RESULTS.md` / `RESULTS_KO.md` |
| Independent review | v1 code review (3 P1, 4 P2 found), fix recheck (1 new P1 found), second recheck PASS before v2 |
| Independent results audit | all numbers recomputed from raw lifetimes, 0 analysis mismatches; 2 P1 in `RESULTS_KO.md` (missing H4 correct-count row; an unsupported cause for the ^ failures) and P2/P3 wording fixed in the documents |

## CPU ledger (PGC-001, registered cap 20 CPU-h)

| Run | CPU s | Basis |
|---|---:|---|
| Development smoke (pre-pilot) | 433 | measured |
| Pilot | 12,253 | measured |
| Engineering smokes | 386 | measured |
| Confirmatory v1 (cancelled) | ≤ 4,860 | upper bound: 13.5 min wall × 6 workers, files unopened |
| Confirmatory v2 | 47,034 | measured |
| Calibration, profiling, tests, reviewer probes | ≈ 1,000 | estimate |
| **Total** | **≈ 66,000 (≈ 18.3 CPU-h)** | measured 60,106 + v1 bound 4,860 + estimate ≈ 1,000 |

No GPU, no gradient training, no paid service.

## Next

The verdicts point at one likely bottleneck (an interpretation, not yet tested by intervention): the library only grows and every atom costs the same to search with, so second-generation reuse added no identifications (H3b not supported), and equally many atoms without grounded content identified fewer phenomena than no reuse on average (descriptive, beside H2). Ordered by what the evidence makes most informative:

1. Knowledge-shaped search: make an atom's search cost depend on its measured contribution, and consolidate atoms that never contribute; re-test full vs gen1. Separates "higher-generation knowledge is useless here" from "it is drowned by branching".
2. Deeper worlds in which first-generation knowledge cannot compensate, to re-test H3b.
3. Concept invention: every atom is now the explanation of an observed phenomenon; test whether compressing structure shared across established explanations lets the Core form auxiliary concepts no phenomenon names. (The ^ gap itself is not evidence for this: gen1 solved all nine 2^x phenomena, eight with size 4–5 constructions from S, K and explained atoms.)
4. An unending stream of phenomena, to test whether knowledge-construction ability itself improves rather than saturating.

Heterogeneous-foundation fusion is not started.

## Provenance of components

| Class | Components |
|---|---|
| HUMAN_SPECIFIED_PRIOR | {S, K} and reducer limits; Church-numeral input encoding and decoder; size-ordered enumeration; shortest-consistent preference; establishment rule (≥ 4 observations, ≥ 1 passed risky prediction); probe ranking; budgets |
| CORE_GENERATED | every acquired atom, hypothesis, probe input choice, establishment, retraction, construction provenance |
| EVALUATOR_ONLY | world expressions, value tables, levels; correctness scoring; necessity analysis; controls' yoking schedules |
| EXTERNAL_RESEARCH_AGENT | the PGC design itself, the world generator, the conditions and hypotheses |
