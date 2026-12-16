# PGC-002 | Is the value of higher-generation knowledge masked by search cost? Pre-registration

Registered before any lifetime on the confirmatory seeds is run. Lineage: PGC-001 (`a02139e`), whose code, results and verdicts are unchanged.

## 1. Question

PGC-001 found that reusing grounded knowledge widens what the Core can identify (H1, H2), but full reuse did not beat first-generation-only reuse (H3b: 1 win, 4 ties, 5 losses). Two readings remain open:

- **masked**: higher-generation atoms carry value, but a library that only grows makes every atom equally expensive to search with, so the branching they add cancels it;
- **absent**: in those worlds higher-generation knowledge is not needed.

Post-hoc and exploratory (PGC-001 period logs, not a confirmatory result): in the `full` condition the completed enumeration size fell from 9 (library 4–10 atoms, period 1) to 3 (library 20–34 atoms, period 4 onward), and no world established anything new after period 5 of 12. The `gen1` library stayed at 9–13 atoms and its completed size at 4–5. This motivates the question; it does not answer it.

## 2. Design: 2 × 2

| | size order (PGC-001) | contribution order |
|---|---|---|
| full library (`reuse=explain`) | `full` | `full_contrib` |
| first-generation library (`reuse=explain_gen1`) | `gen1` | `gen1_contrib` |

Only the search order differs between columns. Probing, establishment, retraction, hypothesis preference, promotion, budgets and observation counts are those of PGC-001. Atom deletion or consolidation is **not** part of PGC-002; it is a separate, later experiment.

**Enumeration.** One enumerator for both orders: library atoms get integer leaf costs, an application node adds a fixed cost, and constructions are produced in increasing total cost, cheapest-first, with each behaviour kept at the first (cheapest) construction found in the period, as in PGC-001. A library atom whose behaviour is reached by a construction cheaper than its own leaf cost is placed at that cheaper cost (it remains an atom: its size is 1 and its tree is itself); under size order this cannot occur.

- Size order: every leaf costs 1, an application costs 0. This reproduces the PGC-001 Core exactly (test `test_size_order_reproduces_the_pgc001_core`: identical record for the PGC-001 engineering smoke 9004).
- Contribution order: in units of 1/4 bit, an application costs 1 bit and a leaf `a` costs `round(4 · (1 − log2 p(a)))`, `p(a) = (u(a) + 1) / (U + |L|)`, where `u(a)` counts the leaf occurrences of `a` in the construction trees of the phenomena the Core currently holds as established (tree recorded at establishment; removed on retraction), `U = Σ u` over the library, `|L|` the library size. Costs are recomputed at the start of every period from the Core's own state only; nothing evaluator-side enters. With no established explanation every leaf costs the same and the order equals size order (test `test_contribution_order_equals_size_order_before_any_explanation`).

**Declared coupling.** The hypothesis preference (shortest construction first) is unchanged code, but under contribution order the size recorded for a behaviour is the size of its cheapest-cost construction, which can exceed its minimal size.

## 3. World family

PGC-001's flat family left little headroom (`gen1` mean 30.0 / 32) and seldom contains phenomena built from other phenomena, so it cannot show the value of higher-generation knowledge even if it exists. PGC-002 uses the **hier** family (`World(seed, family="hier")`): 8 unary and 3 binary roots drawn by the PGC-001 sampler with size ≤ 4, then 16 unary and 5 binary phenomena each derived from earlier phenomena by one step (successor; an operation with a constant; an operation of two phenomena; substitution of one phenomenon into another; an operation with `x`; for binary phenomena the analogous steps with unary and binary parents). Admissibility filters are PGC-001's. The derivation graph and depth are evaluator-only.

Scope this sets: results speak to stepping-stone worlds of the Church arithmetic family (succ, +, ×, ^, constants 0–3). They make no claim about a held-out generative grammar or another representation; that is a later test.

**Difficulty calibration (non-voting).** Only the `gen1` size-order arm, on seeds 9351 and 9352, to check headroom: 22 and 19 of 32 phenomena correct (mean 20.5, below the 28.8 ceiling), 0 wrong final explanations, 1 false establishment in each world, correct phenomena up to derivation depth 4; Core CPU 922 s and 687 s (total with scoring 1,163 s and 738 s). No world parameter was changed after calibration. No other arm was run in a hier world before registration, so no contrast between arms was seen. Files: `pgc/results/pgc002_calibration/`.

## 4. Seeds and budget

Confirmatory worlds: seeds **9401–9410**, generated for the first time by the confirmatory run. Per lifetime: 12 periods, 25,000,000 allocations per period, 8 probes per period, 3 initial probes per arity (PGC-001 values). Each (world, condition) runs once; no seed is replaced; failed or interrupted lifetimes are kept and reported.

## 5. Primary metric and decision rule

Primary metric: number of phenomena whose final explanation is evaluator-correct (PGC-001 scorer: independent de Bruijn normaliser on the expanded {S, K} term, every evaluation input with value ≤ 300).

Each hypothesis is a per-world contrast over the 10 worlds. **Supported** iff at least 7 of 10 worlds have a positive contrast, the exact one-sided sign-flip p ≤ 0.05, and the mean contrast is positive. Otherwise not supported; a non-supported result is not evidence of equality.

| | Contrast per world | Role |
|---|---|---|
| H1 | (full_contrib − gen1_contrib) − (full − gen1) | primary: interaction |
| H2 | full_contrib − gen1_contrib | primary: simple effect under contribution order |
| H3 | full_contrib − full | contribution order with the full library |
| H4 | gen1_contrib − gen1 | contribution order with the gen1 library |
| R | full − gen1 | PGC-001 H3b in the hier family (reported with two-sided p) |

**Registered readings** (applied in this order):

1. H1 and H2 supported: evidence for **masked** value of higher-generation knowledge in this world family.
2. H3 and H4 supported, H1 not: a **general search improvement**, not an effect of higher-generation knowledge.
3. H1 and H3 supported, H2 not: contribution order relieves the burden of the larger library, but full does not exceed gen1.
4. Any condition with mean correct ≥ 28.8 (90 % of 32): **inconclusive at ceiling**; no conclusion that higher-generation knowledge is unnecessary.
5. Otherwise: no registered pattern; each hypothesis is read on its own.

## 6. Secondary measures (reported, no decision)

Per lifetime: candidate applications visited, allocations, observations, maximum construction size and completed cost per period, periods ended by budget, last period with a new establishment, library size, CPU spent computing the order (`order_cpu_sec`) and total Core CPU, false establishments, retractions, correct phenomena of derivation depth ≥ 2, correct explanations using an atom of generation ≥ 2. Contrasts reported without decision: H1 on depth ≥ 2 phenomena; false establishments contribution − size for each library; H2 and H3 at matched Core CPU (the treatment's correct count at the last period whose cumulative CPU does not exceed the control's total).

Observation cost is identical across conditions by design (8 probes per period); it is reported to confirm this.

## 7. Resources

Gradient-free CPU research on the local 8-core host; no gradient training, GPU, paid service or oracle input to the Core. Registered cap for PGC-002 including calibration, failures, review probes and analysis: **15 CPU-hours**; at most 6 concurrent lifetimes.

## 8. Provenance

| Class | Components |
|---|---|
| HUMAN_SPECIFIED_PRIOR | {S, K} and reducer limits; Church encoding; cost-ordered enumeration; the contribution code (Laplace counts, 1 bit per node, 1/4-bit units); hypothesis preference; probe and establishment rules; budgets |
| CORE_GENERATED | every acquired atom, hypothesis, probe input, establishment, retraction; the contribution counts and therefore the order |
| EVALUATOR_ONLY | world expressions, tables, derivation graph and depths, levels; correctness; all analysis |
| EXTERNAL_RESEARCH_AGENT | the PGC-002 question, the hier family, the conditions, hypotheses and readings |

## 9. Changes after registration

None to the rules above. A defect found in code after registration voids the run: the defect is fixed, the registration is versioned, and fresh seeds are drawn (PGC-001 precedent).
