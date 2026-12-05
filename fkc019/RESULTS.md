# FKC-019 results — Recursive theory construction and coherence

One fixed constructor reused its own theories for seven levels of derivation in each of three runs. It produced 62 distinct theory types that no single join or meet over the complete inherited reference bank could reproduce. The recursive banks nevertheless certified fewer fresh relations than their frozen-parent controls. Running the same constructor on demand produced substantially stronger bounds without acquiring a new compound catalogue.

## A fixed constructor for theories

The experiment uses the original three-element algebra and the inherited grammar over four-coordinate tuples. A theory is a set of tuples described by a conjunction of grammar clauses. `H(S)` is the intersection of all clause model sets containing a set of observations `S`. The constructor repeatedly takes the clause hull of its current models together with all their primitive products. It reaches a fixed point called `J(S)`. The process supplies its own counterexamples whenever two current models produce a tuple outside their putative theory.

Every inductive definable superset of the initial observations contains `H(S)`. It contains the next set of primitive products, and consequently their clause hull. Iterating this argument proves that `J(S)` is the least inductive definable superset. Two certified theories therefore have an inductive meet given by their intersection and an inductive join given by `J` of their union. A generated theory can be used as a parent without further investigator decisions about its mathematical form.

Repeated joins alone collapse to one join of the starting theories by associativity. The corresponding property holds for meets. The experiment tests mixed constructions against both flattenings. It does not claim irreducibility under arbitrary mixed expressions.

## E1. Recursive construction under the same proposal budget

Each lineage began from 16 sampled FKC-018 compound types. Both arms used the same uniform policy over eligible overlapping and incomparable pairs. The frozen-parent arm retained new theories for reasoning and restricted further construction to the founders. The recursive arm could immediately select any newly acquired theory as a parent. All arms completed 80 proposals under the same primitive-pair limit.

| Seed | Frozen-parent types learned | Recursive types learned | Maximum recursive depth | Recursive types beyond either flat construction |
| --- | ---: | ---: | ---: | ---: |
| 19031 | 142 | 150 | 7 | 24 |
| 19037 | 149 | 148 | 7 | 10 |
| 19051 | 152 | 145 | 7 | 28 |

The reference bank contains 18,008 oriented models from prior compounds, earlier extensional relations and primitive-certified clauses. Of the types outside that entire bank, the frozen-parent runs constructed 404 distinct types across lineages and the recursive runs constructed 422. All frozen-parent outputs are flat combinations. The recursive outputs include 62 distinct types beyond both flattenings.

For a candidate theory `T`, joining every reference model contained in `T` yields the largest possible flat join within it. Intersecting every reference model containing `T` yields the smallest possible flat meet above it. In the first checked example, a depth-three meet has 39 models. Its largest flat join has 35 and its smallest flat meet has 43. Its parent identities, models and proof checks are archived.

The constructor reused learned theories with the same admission and induction rules throughout. The study stopped at the registered proposal cap. Sustained development beyond that cap remains open.

## E2. Use on new bases

All 128 bases were newly sampled. Their exact relation types were absent from the inherited reference bank. Each theory arm used the same inherited 64-node positive term recipe prefix. That prefix witnessed 1,288 of the 1,309 reachable tuples across the cases.

| Upper-bound method | Exact certificates | Upper bound matched exact closure in hindsight |
| --- | ---: | ---: |
| Shared individual clauses | 39 | 48 |
| All primitive-certified individual clauses | 51 | 60 |
| Full archived compound catalogue plus shared clauses | 72 | 85 |
| Seed 19031 founders / frozen-parent / recursive | 56 / 70 / 64 | 68 / 83 / 77 |
| Seed 19037 founders / frozen-parent / recursive | 56 / 67 / 57 | 66 / 80 / 68 |
| Seed 19051 founders / frozen-parent / recursive | 56 / 75 / 70 | 67 / 88 / 83 |
| Demand-driven inductive hull | 113 | 128 |
| Direct exact closure | 128 | 128 |

Each recursive bank improved on its founders alone. Relative to the corresponding frozen-parent bank, the recursive arms gained zero exact certificates and lost 6, 10, and 5 respectively. Theory counts were comparable. In a diagnostic using each lineage's founder inference as the starting bound, 12, 1, and 15 theories beyond either flattening could exclude an additional tuple in at least one fresh context. In the actual whole-bank sequence, such theories contributed four marginal exclusion steps in one lineage and zero in the other two. A new theory can be applicable and informative on its own while contributing little additional information to the whole bank.

The demand-driven path starts `J` from the generating tuples. It uses the clause grammar and primitive, without needing the bank of compound models. Its upper bounds agreed with independently computed closure in all 128 cases. Only 113 cases had enough positive witnesses to certify exactness internally. The other 15 left 21 allowed tuples unwitnessed. The perfect upper-bound match is an empirical result for this cohort. The induction proof establishes a sound upper bound generally in this algebra.

## Computational accounting

The recursive lineages used 288,282–324,076 ordered primitive pairs for construction. The frozen-parent lineages used 377,299–431,031. Measured construction was slower in the recursive arms, at about 139–148 ms elapsed versus 51–56 ms. The recursive selection pass considers a growing parent pool. Storing a lineage's model masks took about 3.3–3.5 kB and the provenance records about 6.5–7.0 kB in the recorded encodings. These exclude work ledgers and cached orientations. The full inherited compound bank had about 336 kB of oriented mask payload and took about 261 ms to apply in this run.

With inputs and constructor prepared, demand-driven bounds took 10.4 ms median elapsed for the cohort. Adding constructive witness reuse took about 32.9 ms. Direct exact closure took 16.1 ms median. Including the common sampling cost and the recorded constructor startup gave about 275 ms for the demand path and 199 ms for direct closure. The demand result reduced dependence on an eager theory catalogue. It supplied fewer exact certificates than direct closure and took longer when its witness work was included.

The archived FKC-018 full cold acquisition proxy was 2.91 s elapsed. It is an additional source cost for inherited compound-bank paths. The demand path requires the fixed grammar and source of positive recipes, with no need to rerun compound acquisition. Its measured startup reopened the prior archive as part of this controlled comparison. The JSON readout records separate CPU and elapsed costs, repeated timing ranges for demand and direct closure, and independent verification.

These outcomes separate structural novelty from usefulness. Mixed recursion can produce inductive distinctions beyond a flat inherited bank. Under this fixed selection policy, additional depth and those distinctions gave little marginal reasoning benefit. The stronger fresh result came from constructing the least admissible theory for the query at hand. Whether a learner can acquire the right jointly useful theories with less effort remains open.

[Registry](registry/) · [Independent readout](results/summary.json) · [Handoff](RESUME_HANDOFF.md)
