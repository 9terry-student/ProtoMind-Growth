# PGC-005 | Is the loss from withdrawing parent atoms specific to their children? Pre-registration

Registered before any lifetime on the confirmatory seeds is run. Lineage: PGC-004 (`c32c106`), whose code, results and verdicts are unchanged; its report was narrowed on the owner reviewer's evaluation before this registration.

## 1. Question

PGC-004 showed, in this setting, that keeping the acquired parent atoms together with the hypotheses already built on them led to more discoveries than withdrawing them and adding size-matched evidence-free controls (keep − control 9–1–0, +3.2, p = 2/1024). It did not separate the atom from the hypotheses, it did not show necessity for any single child, and the loss also appeared on non-target phenomena (+3.0, 9–1–0, secondary), so specificity was not tested. The controls cannot be assumed harmless (remove − control +0.7, p = 0.06, secondary).

PGC-005 asks: when two matched sets of the Core's parent atoms are withdrawn in separate arms, does withdrawing a phenomenon's **own** parent atoms cost its identification more than withdrawing **other** parent atoms, by more than the same difference on phenomena whose parents were not the ones withdrawn?

The tested unit is, as in PGC-004, an acquired atom **together with** the hypotheses built on it at the fork. The atom alone is not separated.

## 2. Design

All arms run the PGC-001 Core with the full library (`reuse=explain`), size order, hier world family. Periods 1–2 are identical in all arms. At the start of period 3 (the fork), from the Core's state at that moment, the experimenter computes:

- **parent links**: for each open derived phenomenon, the acquired library atoms that currently explain its established parents (the Core's actual acquisitions; the derivation graph is evaluator-only). A phenomenon without such a link is not a child.
- **parent atoms**: the union of the links.

**Split.** Every parent atom is assigned to half A, half B, or neither (kept in all arms). `targets_A` (`targets_B`) are the children all of whose parent links lie in A (B); children with links in both halves or in the kept atoms are unscored and reported. For an assignment, eight relative imbalances |x − y| / max(x, y) (0 if both are 0) are computed between A and B:

1. number of atoms; 2. sum of their promotion sizes; 3. number of hypotheses dropped with them (distinct candidates at the fork, not a current explanation, built on an atom of the half); 4. mean construction size of those hypotheses; 5. their mean tree depth; 6. number of targets; 7. mean evaluator level of the targets (an unknown level counts as the level horizon + 1); 8. mean derivation depth of the targets.

Among assignments with both target groups non-empty, the split is the one with the **most targets** whose largest imbalance is **at most 0.35**; remaining ties go to the smaller largest imbalance, then to the smaller (A, B) in sorted atom order. If no assignment is within 0.35, the split is the one with the smallest largest imbalance (then most targets, then atom order) and the world is flagged `fallback`. If no assignment has both groups non-empty, no atom is withdrawn in any arm and the world contributes a zero difference (`no_split`). A always holds the smallest atom of A ∪ B. All four arms compute the same split from the same state.

**Arms.**

| Arm | At the fork |
|---|---|
| `split_a_control` | withdraw A; drop hypotheses built on A (current explanations kept); add one size-matched control atom per withdrawn atom |
| `split_b_control` | the same for B |
| `split_a_remove` | withdraw A and drop its hypotheses, no controls |
| `split_b_remove` | the same for B |

Withdrawal, the drop rule, re-screening of rebuilt hypotheses and the control draw are PGC-004's, unchanged (`pgc/core.py` `Core.withdraw`). In the control arms the library size at the fork equals the un-withdrawn library in both arms, so the branching of enumeration at the fork is the same in A and B; all arms keep the same allocation budget. In the remove arms the library is smaller by |A| or |B|, which the split keeps within the tolerance.

**Why a crossover.** For the children of A, withdrawing B is a non-parent withdrawal matched in kind (other parent atoms of the same Core), count, size, dropped hypotheses and branching; and the children of B are non-targets that have the same opportunity as the children of A (both have established parents with acquired atoms), matched in difficulty by the split. Each half is thus the non-parent control for the other half's children.

**Departures from the owner reviewer's recommendation, with reasons.**

- *Non-parent atoms*: other parent atoms rather than acquired atoms that are parents of nothing. Atoms that are parents of nothing differ in kind and could not be matched in number (PGC-004 design data: about 5 such atoms against about 7 parent atoms per world), and non-targets would then lack the opportunity of an established parent.
- *Acquisition lineage*: parent atoms connected through first-construction ancestry are not forced into the same half. With that constraint, 3 of 12 design worlds had no admissible split and 4 more only lopsided ones (one half of 1 atom). Instead, the retained descendants of a withdrawn half and the use of the other half's atoms are recorded per arm.
- *Hypothesis depth*: both construction size and tree depth of the dropped hypotheses are balanced.

**Information boundary.** The split uses the evaluator-only derivation graph and levels; it is an experimenter intervention. The Core receives nothing from it except the change to its own library and candidate lists.

## 3. Design data (exploratory, non-confirmatory seeds; not a result)

The Core's state at the fork on seeds 9601–9610 (PGC-004 worlds, whose fork states this code reproduces: same eligible sets 10/10) and 9351, 9352, computed with `pgc/design_split.py` (files `pgc/results/pgc005_design/`, 1,577 CPU s), and the split rule applied by an independent exploratory script:

| | value |
|---|---|
| parent atoms per world | 5–9 (30 earlier hier lifetimes: 4–10) |
| worlds within tolerance 0.35 | 11 of 12 (one fallback, largest imbalance 0.50) |
| scored targets per world | mean 8.3, minimum 5; smaller group ≥ 2 |
| dropped hypotheses A / B | e.g. 13/10, 34/29, 191/132, 44/43 |
| tolerance 0.25 instead | 3 of 12 worlds without an admissible split |

The tolerance and the eight measures were chosen on these data; no outcome after the fork was computed for any split.

## 4. Seeds and budget

Confirmatory seeds **9701–9710** (hier), generated for the first time by the confirmatory run. Per lifetime: 12 periods, 25,000,000 allocations per period, 8 probes per period, 3 initial probes per arity. Each (world, arm) runs once; no seed is replaced; failed or interrupted lifetimes are kept and reported. The comparison unit is the world.

## 5. Primary contrast and decision rule

Per world, with X(T) the number of phenomena in T whose final explanation is evaluator-correct in arm X (control arms):

  **I = [B(targets_A) − A(targets_A)] − [B(targets_B) − A(targets_B)]**

For the children of A, B(targets_A) − A(targets_A) is the loss from withdrawing their own parents minus the loss from withdrawing other parents; the second bracket is the same difference on non-targets (the children of B). I > 0 means the withdrawal loss falls more on the children of the withdrawn atoms. The single primary hypothesis is **I > 0**: supported iff at least 7 of 10 worlds are positive, the mean is positive, and the exact one-sided sign-flip p (all 2^10 sign assignments, zero differences included) is ≤ 0.05. Not supported is not evidence of equality.

Before the contrast is read, the analysis stops if a world lacks an arm or if the four arms of a world differ in their period logs (CPU excluded), events or intervention record up to the fork.

**Registered readings** (in this order), with totals over the 10 worlds:

1. Targets identified with their own parents kept (B(targets_A) + A(targets_B)) < 10: **inconclusive at floor**.
2. Both that total and targets identified with their own parents withdrawn (A(targets_A) + B(targets_B)) ≥ 90 % of all targets (integer arithmetic): **inconclusive at ceiling**.
3. Primary supported: **specific**: withdrawing a phenomenon's own parent atoms, with the hypotheses built on them, cost its identification more than withdrawing a matched set of other parent atoms.
4. Otherwise: specificity not shown.

## 6. Secondary measures (reported, no decision)

The same contrast in the remove arms (without control tokens); each bracket of I separately; B − A on the unscored children and, separately, on all phenomena that were not children at the fork; remove − control per half (effect of the control tokens); per arm: dropped candidates, retained descendants of the withdrawn half and the own targets identified using them, own targets identified using the other half's or kept parent atoms, targets identified using a control atom, candidates visited and maximum size after the fork, library size, observations, Core CPU, false establishments and retractions; the achieved imbalances, fallback and no-split worlds.

## 7. Engineering checks before registration (non-voting)

- `parent_links` replaces the inline selection of `parent_atoms` and `Core.built_on` replaces the inline test in `Core.withdraw`; PGC-004 `full_control` and `full_remove` records on a small budget are identical before and after (seed 4245), and the PGC-004 eligible sets are reproduced on all ten PGC-004 worlds.
- Tests: 40 pass, including: the four arms share the history and the split and each withdraws its own half; target groups lie inside their half and meet the tolerance; a hand-derived optimum, fallback and no-split on synthetic fork states; `analyze()` run end to end on ten synthetic worlds reads a specific pattern as specific, the reversed pattern as floor and equal patterns as specificity not shown.
- The independent pre-registration code review found no defect that would change a verdict; it found that the secondary "unscored" measure counted every non-target instead of the unscored children defined in §2 (now two measures, §6), and that no test ran `analyze()` end to end or checked the split against an independently derived optimum (tests added).
- Full-budget smoke, seed 9351 (design seed), control arms: the split equals the one the independent exploratory script chose for this world (A 5 atoms, B 4; targets 6 and 6; dropped hypotheses 13 and 10; largest imbalance 0.23). Targets identified: `split_a_control` A 3, B 5; `split_b_control` A 2, B 5; I = −1. One world, not evidence. No rule, parameter or seed was changed after it. Files: `pgc/results/pgc005_smoke/`.

## 8. Resources

Gradient-free CPU research on the local 8-core host; no gradient training, GPU, paid service or oracle input to the Core. Registered cap for PGC-005 including design data, tests, smoke, review probes and analysis: **14 CPU-hours**, with 0.75 CPU-h reserved for unmeasured reviewer probes; at most 6 concurrent lifetimes. Expected confirmatory cost ≈ 40 × 900 s ≈ 10 CPU-h (mean total CPU per hier lifetime in PGC-002–004: 858–937 s). Spent before registration: design data 1,577 s and smoke 2,632 s measured; test runs, identity checks and exploratory split computations ≈ 2,400 s (estimate from wall time); about 1.8 CPU-h in all. The cap was raised from a draft 13 CPU-h after the smoke showed 1,300 s per lifetime on its world, before any confirmatory lifetime.

## 9. Provenance

| Class | Components |
|---|---|
| HUMAN_SPECIFIED_PRIOR | {S, K} and reducer limits; Church encoding; size-ordered enumeration; hypothesis preference; probe and establishment rules; budgets |
| CORE_GENERATED | every acquired atom, hypothesis, probe input, establishment, retraction; the candidate pool controls are drawn from |
| EVALUATOR_ONLY | world expressions, tables, derivation graph, levels; parent links, split and targets (experimenter intervention); correctness; all analysis |
| EXTERNAL_RESEARCH_AGENT | the PGC-005 question, split rule, tolerance, arms, hypotheses and readings (with the owner reviewer's recommendation) |

## 10. Changes after registration

None to the rules above. A defect found in code after registration voids the run: the defect is fixed, the registration is versioned, and fresh seeds are drawn.

## 11. Commands

```
python -m pgc.run --seeds 9701-9710 --conds split_a_control,split_b_control,split_a_remove,split_b_remove --family hier --out pgc/results/pgc005_confirmatory --workers 6
python -m pgc.analyze_split pgc/results/pgc005_confirmatory --save pgc/results/pgc005_analysis.json
```
