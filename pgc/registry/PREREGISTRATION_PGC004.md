# PGC-004 | Are the Core's own parent atoms needed for the discoveries of their children? Pre-registration

Registered before any lifetime on the confirmatory seeds is run. Lineage: PGC-003 (`f0ed592`), whose code, results and verdicts are unchanged.

## 1. Question

PGC-003 manipulated the world (removing the first derived rung) and found the full library lost some deep identifications (H3, p = 0.049), but the direct interaction was not supported (H1, p = 0.20). Its counterexamples showed why a world manipulation does not separate sources of knowledge: an unrelated filler's explanation became material for a deep phenomenon (9507), and the first-generation library also reused stepping stones (9508). The owner's reviewer recommended an intervention on the Core instead: keep the world, the observations and the learning history fixed, and make only the specific acquired atoms that explain parents available or unavailable for later search, with branching matched by controls of the same size.

PGC-004 asks: after a shared history, if the atoms the Core acquired by explaining the parents of still-open derived phenomena are withdrawn from later search and replaced one for one by size-matched control atoms, does the Core identify fewer of those phenomena?

What the test can show is the value of the parent knowledge **as a reusable building block** (an atom of size 1). It does not remove the parent knowledge itself: the parent phenomena stay explained, and their behaviours can still be rebuilt from other atoms by search.

## 2. Design: three arms from one history

All arms run the PGC-001 Core with the full library (`reuse=explain`), size order, in the PGC-002 hier world family. Periods 1–2 are identical in all arms (same world, observations, establishments, promotions). At the start of period 3 (the fork) the experimenter selects, from the Core's state at that moment:

- **eligible phenomena**: derived phenomena (at least one parent in the derivation graph) that are not established and have at least one established parent whose current explanation is an acquired library atom;
- **parent atoms P**: those explanation atoms.

Then:

| Arm | Change at the fork |
|---|---|
| `full_keep` | none (the selection is only recorded) |
| `full_control` | P leaves the library; every candidate hypothesis built on an atom of P is dropped unless it is a current explanation of some phenomenon; each atom of P is replaced by a **control atom** of the same promotion size |
| `full_remove` | as `full_control` but without control atoms (smaller library) |

A term is **built on P** if its recorded construction (the atoms in its construction tree, or the atom mask recorded at its last or first construction) contains an atom of P.

**Control atoms** are drawn, with a random stream separate from the Core's, uniformly from the Core's own constructed behaviours of the matching size (any size if none) that are not library atoms, not built on P, and neither a candidate nor an explanation of any phenomenon at the fork (taken before any candidate is dropped); i.e. constructions with no evidential support and no withdrawn knowledge. They make the number of atoms, and therefore the branching of enumeration, equal to `full_keep` at the fork; all arms keep the same allocation budget. After the fork each arm promotes what it establishes, so library size and the number of observations (probes go only to phenomena with candidates) follow each arm's own discoveries; both are reported, not equalised.

**Withdrawal is permanent**: a withdrawn atom never re-enters the library (promotion of its behaviour is blocked); its behaviour may be rebuilt by enumeration as an ordinary composite term. A dropped hypothesis is screened afresh if search rebuilds it without P, and a term whose first-construction record went through P gets a new record when rebuilt. Atoms whose first construction used an atom of P (descendants) stay in the library; their use is reported.

**Information boundary.** The selection uses the evaluator-only derivation graph; it is an experimenter intervention, not information to the Core. The Core receives nothing from it except the change to its own library and candidate lists. `full_keep` is the unchanged full Core (test `test_keep_arm_is_the_unchanged_full_core`: identical record to `full` apart from the two configuration fields).

**Departures from the reviewer's recommendation, with reasons.**

- *Targets*: all eligible derived phenomena rather than only depth ≥ 2. Design data below: with depth ≥ 2 only, the full Core later identified on average 2.9 eligible phenomena per world (minimum 0) after a period-2 fork, too few for a per-world test; with all derived phenomena 5.7 (minimum 2). The depth ≥ 2 subset is a secondary measure.
- *Fork at period 2*: in the design data the full Core identified almost nothing new after period 4, so a later fork leaves nothing to measure.
- *Dropping hypotheses built on P*: without this, candidates constructed before the fork from parent atoms stay available and the withdrawn knowledge leaks into later establishments.
- *A third arm without controls* (`full_remove`), secondary only: it shows how much the controls themselves cost or help.

## 3. Design data (post-hoc, from published lifetimes; not confirmatory)

From the 20 full-library hier lifetimes of PGC-002 (`full`, seeds 9401–9410) and PGC-003 (`full@hier`, 9501–9510), computing at each candidate fork period the eligible set (using atom explanation records) and how many of those the full Core identified by the end:

| Fork after period | eligible (mean, min) | later identified by full (mean, min) | parent atoms (mean) | acquired atoms (mean) |
|---|---|---|---|---|
| 1 | 6.7, 3 | 4.5, 1 | 3.8 | 5.3 |
| **2** | **8.9, 4** | **5.7, 2** | 7.3 | 12.7 |
| 3 | 8.1, 5 | 4.0, 0 | 8.8 | 19.6 |
| 4 | 6.3, 2 | 1.9, 0 | 7.8 | 23.1 |
| 2, depth ≥ 2 only | 5.0, 1 | 2.9, 0 | 4.7 | 12.7 |

The fork period was chosen as the one with the largest mean of later-identified eligible phenomena.

## 4. Seeds and budget

Confirmatory seeds **9601–9610** (hier family), generated for the first time by the confirmatory run. Per lifetime: 12 periods, 25,000,000 allocations per period, 8 probes per period, 3 initial probes per arity. Each (world, arm) runs once; no seed is replaced; failed or interrupted lifetimes are kept and reported. The comparison unit is the world (10 paired worlds; the three arms of a world share the history up to the fork, which the analysis checks).

## 5. Primary metric and decision rule

Primary metric: number of eligible phenomena whose final explanation is evaluator-correct (PGC-001 scorer).

**Single primary contrast**: `full_keep − full_control` per world. **Supported** iff at least 7 of 10 worlds are positive, the mean is positive, and the exact one-sided sign-flip p (all 2^10 sign assignments, zero differences included) is ≤ 0.05. Not supported is not evidence of equality.

**Registered readings** (in this order):

1. Total eligible identified by `full_keep` < 10 (mean < 1 per world): **inconclusive at floor**.
2. `full_keep` and `full_control` both identify ≥ 90 % of the eligible phenomena (integer arithmetic on totals): **inconclusive at ceiling**.
3. Primary supported: **parent knowledge needed as a building block**: withdrawing the parent atoms, at matched library size, cost discoveries of their open children.
4. Otherwise: not shown that the parent atoms were needed beyond matched controls.

Before the contrast is read, the analysis checks that every world has all three arms and that the arms share their period logs (CPU excluded), events and eligible set up to the fork; a failure stops the analysis and is reported.

## 6. Secondary measures (reported, no decision)

`full_keep − full_remove`, `full_remove − full_control` and `full_keep − full_control` on depth ≥ 2 eligible phenomena and on non-eligible phenomena; eligible phenomena identified in `full_keep` with a parent atom in the final tree; in `full_control` with a control atom in the final tree (controls serving as substitute material); in each arm with a descendant of P in the final tree; candidates dropped at the fork; candidates visited after the fork, completed size and maximum size per period after the fork; library size; observations; Core CPU; false establishments and retractions.

## 7. Engineering checks before registration (non-voting)

- Unit and end-to-end tests (32 pass), including: `full_keep` identical to `full`; shared history up to the fork; withdrawn atoms never in the library, in a later establishment tree as an atom, or re-promoted; controls equal in number and promotion size to the withdrawn atoms; the PGC-001 random control unchanged by the shared draw function (identical records before and after the change on a flat world).
- A first implementation failed on a small-budget run: a withdrawn atom's stored construction pointer could lead back through terms later built on it, so its tree did not terminate. Fixed by treating a withdrawn atom as a leaf until rebuilt after the withdrawal (its promotion tree remains in the record for scoring). The same inspection found that hypotheses built on withdrawn atoms before the fork would leak; the drop rule in §2 was added.
- The independent pre-registration code review then found two defects that would have voided the run: (1) dropped hypotheses stayed marked as screened, so search could never re-admit them even when it rebuilt them without P, biasing `full_keep − full_control` upward; (2) the control pool was taken after the drop, so dropped hypotheses could become controls, and it admitted terms built on P, so withdrawn knowledge could return as a control. Both fixed as stated in §2, with regression tests; the first test fails on a copy of the code with the defect restored. It also found that the analysis did not stop when a world lacked an arm, and that the history check did not compare fork period and parent atoms across arms; both fixed.
- A full-budget smoke on seed 9352 had started on the defective code; it was cancelled after 12 minutes when the review arrived. Its two finished lifetimes (`full_control` 700 s, `full_remove` 655 s CPU) are kept unopened for results in `pgc/results/pgc004_smoke_prefix_defective/`.
- Full-budget smoke on the fixed code, seed 9352 (a PGC-002 calibration seed), all three arms: history identical up to the fork; 9 eligible phenomena, 6 parent atoms; eligible identified `full_keep` 4, `full_control` 0, `full_remove` 0; other phenomena 19 / 14 / 14; candidates dropped 28 (control, remove); final library 25 / 16 / 10 atoms; observations 190 / 166 / 166. One world, not evidence. No rule, parameter or seed was changed after it. Files: `pgc/results/pgc004_smoke/`.

## 8. Resources

Gradient-free CPU research on the local 8-core host; no gradient training, GPU, paid service or oracle input to the Core. Registered cap for PGC-004 including smoke, tests, review probes and analysis: **9 CPU-hours**; at most 6 concurrent lifetimes. Spent before registration: design data ≈ 30 s, equivalence check and small runs ≈ 300 s, unit tests ≈ 700 s (estimates from wall time); cancelled defective smoke 1,355 s measured for its two finished lifetimes plus ≈ 700 s for the unfinished one (estimate); smoke on the fixed code 2,039 s measured; review probes not measured. Expected confirmatory cost ≈ 30 × 680 s ≈ 5.7 CPU-h.

## 9. Provenance

| Class | Components |
|---|---|
| HUMAN_SPECIFIED_PRIOR | {S, K} and reducer limits; Church encoding; size-ordered enumeration; hypothesis preference; probe and establishment rules; budgets |
| CORE_GENERATED | every acquired atom, hypothesis, probe input, establishment, retraction; the candidate pool controls are drawn from |
| EVALUATOR_ONLY | world expressions, tables, derivation graph; eligible set and parent atoms (experimenter intervention); correctness; all analysis |
| EXTERNAL_RESEARCH_AGENT | the PGC-004 question, fork period, arms, control rule, hypotheses and readings (with the owner's reviewer's recommendation) |

## 10. Changes after registration

None to the rules above. A defect found in code after registration voids the run: the defect is fixed, the registration is versioned, and fresh seeds are drawn (PGC-001 precedent).

## 11. Commands

```
python -m pgc.run --seeds 9601-9610 --conds full_keep,full_control,full_remove --family hier --out pgc/results/pgc004_confirmatory --workers 6
python -m pgc.analyze_withdraw pgc/results/pgc004_confirmatory --save pgc/results/pgc004_analysis.json
```
