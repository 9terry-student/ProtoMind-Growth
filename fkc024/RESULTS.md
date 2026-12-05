# FKC-024 results — A general completion rule from acquired structure

The learner recovered a general partial-assignment completion rule from generative constraints and certified it on 15 separately acquired extensional relation types. The same rule then supported exact semantic comparison, constructive counterexamples, and comparisons of differently rooted terms on identical support. Cheap primitive reconstruction still recovered the generative prerequisite. The experiment supports a reusable construction principle without establishing a need to retain the historical library.

## E1. What the learner discovered

The learner took the carrier-level observations made available by FKC-023 and inferred the allowed values at each coordinate and the allowed pairs. Within active edge observations, it recovered the relation consisting of `(1,2)`, `(2,1)`, and `(2,2)`. It also learned that either position can be filled with 2 regardless of the admissible value at the other position.

The fixed procedure tests whether the exact relation equals the conjunction of its unary and binary projections. It then seeks an individual fill value at each coordinate that is compatible with every possible value at every other coordinate under all applicable binary relations. If both tests pass, every locally consistent partial assignment has an exact extension. Keep the pinned values and fill every unpinned coordinate with its certified default. Pairs of pinned values hold by the premise. Pairs involving a fill value hold by its certificate. Conversely, a pinned violation excludes every extension.

The investigator supplied this verification criterion, the projection hypothesis, and the use of the earlier term-to-constraint semantics. The learner inferred the relation tables, the defaults, and where the rule applies. The same code processed all 172 distinct exact native relation types from FKC-017.

| Outcome on independent native relation types | Count |
| --- | ---: |
| Exact binary description with verified defaults | 15 |
| Exact binary description without a universal default at every position | 9 |
| Binary projections admitted additional tuples | 148 |

For the 15 accepted types, the independent verifier tested every partial assignment using the types' supported carrier values. The 148 cases establish failures of binary description in this experiment. The nine remaining exact cases establish limitations of the default-filling criterion.

## E2. Comparing terms by constructing separating assignments

A term's rooted interaction graph lowers into unary and binary live-support constraints. Used variables must lie in active fibers, while each edge must have a live carrier pair. A self-edge can further restrict a unary domain. The learned defaults supply an exact way to check whether a pinned coordinate or pair extends to an assignment in the support. The exact unary and pair projections characterize the whole support because each original constraint has arity at most two. A violated projection can therefore be used as a premise for constructing a primitive counterexample.

On 96 new native comparisons at ranks six and nine, the structural program agreed with full primitive evaluation on both support inclusions and on semantic equality. The generated graph edits each toggled one edge without changing the head or losing reachability. Of these edits, 15 of 24 preserved the operation at rank six, and seven of 24 did so at rank nine. The other 74 comparisons across edits and independent pairs yielded assignments verified to separate the two primitive expressions. All these inequivalences changed the live support. The program constructed witnesses by completing observations, without evaluating the full valuation grid.

## D1. The distinction between support and output

The follow-up considered every reachable alternate head of each frozen left-hand graph while keeping its entire interaction set. All 191 rerootings shared the same live support. Of these, 18 preserved the whole output and 173 changed it. The latter cases expose information that is missing from a support-only comparison.

The same completion guarantee gives an exact test involving at most one pinned coordinate. Evaluate the two outputs on the all-default assignment. If they agree, pin an alternate admissible value at either output position while leaving the other at its default. If no such value exists, both output positions have the same singleton domain, which guarantees equality throughout the relation.

This supplied exact decisions or primitive separating witnesses for all 191 rerootings. The same proof and procedure also gave correct answers for all 90 pairs of coordinate positions from the 15 separately certified FKC-017 relations. The statement applies to every relation satisfying the checked default-completion premises. The finite comparisons validate these particular applications.

## Acquisition, use, and limits

The history-free compiler recovered the same live-edge relation and defaults. The one recorded prerequisite reconstruction and induction took about 0.38 ms elapsed. Reopening the inherited archive and inducing the corresponding rule took about 6.16 ms. The separate extensional induction over the 172 native types took about 98 ms after loading them. These outcomes again limit the claim that the historical archive was needed. They preserve the logical dependence on a sequence of structural discoveries.

For 48 comparisons at rank six, median elapsed comparison time was 23.8 ms using the explicit projection prototype and 5.6 ms using direct vectorized valuation. At rank nine the same comparison took 64.0 ms and 63.6 ms. Direct grid setup, native pair acquisition, induction, and independent verification are recorded separately. The symbolic representation uses local unary and binary constraints. The measured prototype explicitly checks pinned projections and does not establish a runtime advantage. Neither exact comparison nor rerooting requires enumeration of a family of distinct term operations. Full-rank-six cardinality remains open.

The result establishes a fixed, checkable reasoning principle reused on two independently acquired kinds of knowledge. The failure cases show where that principle gives up exactness or cannot certify its chosen completion method. Further development would require finding representations or mechanisms for those cases, rather than interpreting the successful subset as a general replacement for exact computation.

[Takeover audit](TAKEOVER_AUDIT.md) · [Registered protocols](registry/) · [Readout](results/summary.json) · [Reproduction and handoff](RESUME_HANDOFF.md)
