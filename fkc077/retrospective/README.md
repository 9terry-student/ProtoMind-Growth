# An interpretation prompted by the pilot, outside the locked endpoint

The numeric symbols in equations are local tool names. Juxtaposition is left-associative application. Every computation here was detached; no example, projection, graph, target or cross-world data went into the learner. These are exploratory observations, not a second confirmatory test. The human notation below explains consequences of actual equations. It does **not** imply that the learner named these maps, inferred every consequence, or discovered a mathematical result new to humans.

## Why a cancellation can generate several genuinely distinguishable forms

The pilot 54001 produced an especially informative episode at P268. In retraction.json, the actual extraction at event 21 is

    28 ((15 x) 26) = x.

Write D(x) = 28 x and E(x) = (15 x) 26. This is D(E(x)) = x. The extractor's two threshold roles are tools 33 and 9. The first outer application had succeeded at row 46770; the second only at row 51450 inside P268, after the P264 cut at 50797 (zero-based offsets). Both are actual successful native rows, not new ground tests supplied to the learner. There is no recorded successful online law-feedback trace for that new row. This is not an ablation proving which observations were indispensable.

The split has a sharp directional meaning. In lambda notation let K a b = a, I a = a, B x y z = x (y z), M a = a a and T a = a (a K). The actual tools 4, 15 and 26 compute M, B and T; 28 implements D(x) = λa. x (K a). Thus E(x) = λa. x (T a). Since T (K a) = a, D(E(x)) reduces to λa. x a, or x under eta. In contrast D(M) = D(T) = I even though M and T are different. In the *reverse* order P = E ∘ D, one gets P(M) = T and P(T) = T. In both computations all three constituent application rows had already been observed before P268. P is idempotent because P² = E ∘ (D ∘ E) ∘ D = P. The open projection was not itself in the pilot's measured pre-expansion live book. retraction.py checks these identities and records the concrete rows.

At this review, the learner actually used the new extraction in 24 native critical-pair outputs. Twenty were old behaviors; one duplicated a new behavior already returned. The three distinct selected operations all remained active. For example, an old P60 partner states (D y) y = 0 y. Taking y = E(x) and cancelling D(E(x)) yields x E(x) = 0 E(x), the actual fifth expansion. The 0 here is a local function name, not the number zero. This is a concrete reason an output can be absent as a previously expressed operation yet obtainable by composing older material.

## A network in the earlier records

To see whether that split was isolated, splits.py examined the *entry* records only (P264 pilot, P304 mature). It factors every literal unary identity with a single variable occurrence on the nontrivial side at each proper internal cut on the path to the variable, writing D(E(x)) = x. Both sides are independently normalized. A proper split requires an actual pre-existing tool input distinguishing E(D(x)) from x in two evaluators and an independently verified idempotent reverse map. This intentionally narrow syntactic frame is not all possible functional decompositions. Distinct split edges use ordered normal forms of their two factors, not names. Multiple spellings may support the same pair.

incidence.py describes shared factors in the *active* entry inventory. A two-by-two block is two distinct D's and two distinct E's with all four Dᵢ(Eⱼ(x)) = x supported. The count is over semantic edge sets; blocks can overlap. The two disjoint pilots had 42 and 415 distinct active proper pairs and 1 and 46 complete blocks. The mature entry records were:

| seed | active proper pairs | different D | different E | complete two-by-two blocks |
| --- | ---: | ---: | ---: | ---: |
| 54101 | 70 | 60 | 12 | 3 |
| 54113 | 137 | 96 | 30 | 25 |
| 54121 | 71 | 55 | 13 | 7 |
| 54133 | 51 | 40 | 14 | 2 |
| 54139 | 88 | 64 | 18 | 9 |
| 54151 | 31 | 28 | 6 | 0 |

For instance, four distinct active equations in 54101 use D₀(x) = 35 x, D₁(x) = 34 x, E₀(x) = (4 12) x and E₁(x) = 8 x. They first appear as shared abstractions at P24, P20, P16 and P20 in row-major order. For Pᵢⱼ = Eⱼ ∘ Dᵢ, it follows that Pᵢⱼ ∘ Pₖₗ = Pₖⱼ: only the outer encoding and inner decoding remain. This forms a four-element rectangular band if all four maps are distinct. In every lineage with such a block, we tested the first one by deterministic factor-digest order: all sixteen products verified symbolically and all six pairs had a concrete distinguishing input. We did not test every block. The distinctness tests are per pair, not a claim that all the learner's functions are globally different. In some blocks two spellings of a factor use different local syntax with the same independently verified normal form.

The four equations were learned; the multiplication law here is a researcher-side deduction. There is no warrant to count those products as spontaneous native proof returns. Nor do three entries of an arbitrary such block logically force the fourth.

## Different encodings, same cancellation pattern

After the mature data were collected, transport.py checked whether the pilot overlap had an analogue among the mature selected proofs. In 54139 it found another new shared abstraction, 33 (1 (16 x)) = x. Here D(x) = 33 x and E(x) = 1 (16 x). Tool 8 supplied one earlier closed example (outer row 38860); tool 14 supplied the other at P305 (outer row 50880, P304 cut 50819). No recorded successful online rule-feedback trace supplies that latter outer result. At the P308 review the new equation appeared as a parent in 47 expansion returns: 43 had earlier meanings and four were the active, separated operations at ordinals 7, 13, 17 and 18. For all four, independent reconstruction verifies one literal cancellation site after placing E(x) into an older partner. This shows actual proof structure, not that no other proof could have made the same function.

Across these disjoint histories, the decoders D have the same normal form and so do local tools 4 and 0. In 54139 the encoder is different: E(x) = λa. x (a (B x)). Thus D(E(x)) again reduces to x, although in reverse order E(D(M)) = λa. a I, unlike the pilot's λa. a (a K). Both worlds possess the partner (D y) y = 0 y and produce x E(x) = 0 E(x) with their respective encodings. The two new behaviors are not the same. These examples were identified after inspection, not by a locked cross-world hypothesis, and no terms were moved between worlds.

The other two active mature outputs (54113) have a different explanation. Let F(x) = 18 x, G(x) = (4 18) x, H(x) = (30 18) x and J(x) = (31 18) x in this world only. An earlier P268 abstraction says F(G(x)) = H(x), and a new P308 abstraction says G(F(x)) = J(x). The recorded ordered pairs of premises are reversed between the two returns: J(G(x)) = G(H(x)) and H(F(x)) = F(J(x)). These describe the two orders for simplifying G(F(G(x))) and F(G(F(x))), respectively. bridges.py checks the two displayed identities and every retained candidate's exact slots, chronology and source. The two patterns are reasons to test what disappears under a controlled omission rather than infer causation from an ordered receipt.
