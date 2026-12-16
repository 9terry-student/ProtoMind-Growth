# PGC-003 | Does the value of higher-generation knowledge depend on the world's stepping stones? Pre-registration

Registered before any lifetime on the confirmatory seeds is run. Lineage: PGC-002 (`bb855ee`), whose code, results and verdicts are unchanged.

## 1. Question

PGC-002 found, in stepping-stone (hier) worlds, that the full library beat the first-generation library under contribution order (H2: 8 wins, 1 tie, 1 loss, +3.3 / 32), but did not show that the search order produced that gain (H1 interaction not supported), and did not manipulate the world.

Post-hoc and exploratory (`pgc/diagnose_pgc002.py`, `pgc/results/pgc002_posthoc_diagnostics.json`; not a confirmatory result):

- The full − gen1 difference lay on phenomena of derivation depth ≥ 2: under size order 8 wins, 2 ties, 0 losses (+2.2) there, against 2 wins, 1 tie, 7 losses (−0.5) on depth 0–1; under contribution order 10–0–0 (+3.5) and 3–3–4 (−0.2).
- Correct derived phenomena whose establishment tree contained an atom explaining one of their parents: full 54 / 154, gen1 32 / 133 (size order).
- An experiment relaxing the contribution-order penalty on new atoms was proposed by the owner's reviewer. It is not run: of the seven atoms the PGC-002 audit found starved, five had been available for 8–59 leaf slots without being used (not new), and an exposure-corrected code raises their costs; on size-order trees neither the PGC-002 frequency code (4.52 / 3.98 bits per leaf, full / gen1) nor an exposure-corrected code (3.81 / 3.22) predicted the atoms of the next established trees better than the uniform code (3.71 / 2.99).

These observations suggest that the full library's advantage comes from reusing knowledge of intermediate phenomena that the world presents. PGC-003 tests this by intervening on the world: it removes the first derived rung while keeping the phenomena that are scored identical.

## 2. Design: 2 × 2, size order

| | hier world | first derived rung removed (`hier_ablate`) |
|---|---|---|
| full library (`reuse=explain`) | `full@hier` | `full@ablate` |
| first-generation library (`reuse=explain_gen1`) | `gen1@hier` | `gen1@ablate` |

All four arms use the PGC-001 Core with size order (the `full` and `gen1` conditions of PGC-002). No contribution order, no atom deletion, no other change to the Core.

**Worlds.** `hier` is the PGC-002 family. `hier_ablate` is generated from the same seed and random stream: every phenomenon of derivation depth 1 is replaced by an unrelated filler of the same arity and expression size, drawn from a separate random stream, whose value table differs from every table of the original world (a size with no admissible filler after 1,000 samples moves to the next size). Roots (depth 0) and all phenomena of depth ≥ 2 keep their expressions and their pids. In `hier_ablate`, depth-2 phenomena lose their depth-1 parents; their roots stay.

**Targets.** The phenomena of depth ≥ 2 (identical in both worlds of a seed). Fillers and derivation depths are evaluator-only.

Generation check on 300 non-confirmatory seeds (0–299): 2,787 fillers, 11 moved to a larger size; mean evaluator level of fillers vs. replaced phenomena 4.63 vs. 4.80 (unary) and 5.43 vs. 5.58 (binary); targets per world 11.7 (6–17).

## 3. Seeds and budget

Confirmatory seeds **9501–9510**, generated for the first time by the confirmatory run; each seed gives one `hier` and one `hier_ablate` world, so the comparison unit is the seed (10 paired worlds). Per lifetime: 12 periods, 25,000,000 allocations per period, 8 probes per period, 3 initial probes per arity (PGC-001/002 values). Each (world, condition) runs once; no seed is replaced; failed or interrupted lifetimes are kept and reported.

## 4. Primary metric and decision rule

Primary metric: number of targets whose final explanation is evaluator-correct (PGC-001 scorer).

Each hypothesis is a per-seed contrast over the 10 seeds, tested with the exact one-sided sign-flip test on the per-seed differences (zero differences included; all 2^10 sign assignments). **Supported** iff at least 7 of 10 seeds have a positive contrast, the mean contrast is positive, and p passes its threshold. H1 and H2 form the primary family with Holm correction at α = 0.05 (the smaller p must be ≤ 0.025 and the other ≤ 0.05; if the smaller fails, both fail). H3 is a condition for reading H1, at α = 0.05. A non-supported result is not evidence of equality.

| | Contrast per seed (targets correct) | Role |
|---|---|---|
| H1 | (full@hier − gen1@hier) − (full@ablate − gen1@ablate) | primary: the full-library advantage shrinks without the first rung |
| H2 | full@hier − gen1@hier | primary: full beats gen1 on derived phenomena (prospective test of the post-hoc pattern) |
| H3 | full@hier − full@ablate | the first rung helps the full library at all |

**Registered readings** (applied in this order):

1. Mean targets correct ≥ 90 % of the mean target count in `full@hier` or `gen1@hier`: **inconclusive at ceiling**.
2. H3 not supported: removing the first rung did not measurably hurt the full library; H1 is not read as a stepping-stone effect.
3. H1 and H2 supported: **stepping-stone dependent**: the full-library advantage on derived phenomena needs the intermediate phenomena in the world.
4. H2 supported, H1 not: full beats gen1 on derived phenomena, but the advantage is not shown to depend on the first rung.
5. Otherwise: no registered pattern; each hypothesis is read on its own.

## 5. Secondary measures (reported, no decision)

full − gen1 on targets in `hier_ablate` (with two-sided p); full − gen1 on non-targets and on all 32 phenomena in `hier` (the latter replicates PGC-002 R on fresh seeds); gen1@hier − gen1@ablate on targets; correct targets whose establishment tree contains an atom explaining a parent present in the world; observations, Core CPU, candidates visited, library size, false establishments and retractions per lifetime; full − gen1 on all phenomena in `hier` at matched Core CPU.

Observation count is not fixed by design: the Core probes at most 8 phenomena per period and fewer when fewer are eligible (PGC-002 audit). It is reported per arm and is not equalised.

## 6. Engineering smoke before registration (non-voting)

Seed 9351 (a PGC-002 calibration seed), 2,000,000 allocations per period (1/12.5 of the registered budget), all four arms. A first design replaced every phenomenon of depth < 2; both `ablate` arms then identified 0 of 16 targets (non-targets 6 each, 128 observations), so the ablated arms sat at the floor and H1 would have reduced to H2. The design was changed to remove only depth 1. The files of that first `ablate` smoke were deleted from the scratch directory before the rerun; the numbers above are from the run output. Second smoke (registered design), targets correct / 16: full@hier 7, gen1@hier 5, full@ablate 7, gen1@ablate 5. No world or Core parameter was changed after the second smoke.

## 7. Resources

Gradient-free CPU research on the local 8-core host; no gradient training, GPU, paid service or oracle input to the Core. Registered cap for PGC-003 including smoke, failures, review probes and analysis: **12 CPU-hours**; at most 6 concurrent lifetimes. Spent before registration: smoke 473 s measured plus ≈ 120 s for the deleted first `ablate` smoke (estimate); PGC-002 post-hoc diagnostics ≈ 60 s (estimate).

## 8. Provenance

| Class | Components |
|---|---|
| HUMAN_SPECIFIED_PRIOR | {S, K} and reducer limits; Church encoding; size-ordered enumeration; hypothesis preference; probe and establishment rules; budgets |
| CORE_GENERATED | every acquired atom, hypothesis, probe input, establishment, retraction |
| EVALUATOR_ONLY | world expressions, tables, derivation graph, depths, fillers, targets; correctness; all analysis |
| EXTERNAL_RESEARCH_AGENT | the PGC-003 question, the ablated family, the conditions, hypotheses and readings |

## 9. Changes after registration

None to the rules above. A defect found in code after registration voids the run: the defect is fixed, the registration is versioned, and fresh seeds are drawn (PGC-001 precedent).

## 10. Commands

```
python -m pgc.run --seeds 9501-9510 --conds full,gen1 --family hier --out pgc/results/pgc003_hier --workers 6
python -m pgc.run --seeds 9501-9510 --conds full,gen1 --family hier_ablate --out pgc/results/pgc003_ablate --workers 6
python -m pgc.analyze_stepping pgc/results/pgc003_hier pgc/results/pgc003_ablate --save pgc/results/pgc003_analysis.json
```
