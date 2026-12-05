# FKC-018 results — Inductive clauses and consolidated theories

ProtoMind constructed a five-clause characterization of the 23-state relation reused in FKC-017. The conjunction is preserved by the primitive even though four clauses fail that check individually. Using the same principle, ProtoMind combined observations from pairs of distinct relations, derived 707 new inductive compound theories, and used them to certify more fresh relations. Direct closure remained faster and exact throughout this setting.

## E1. From relation instances to inductive descriptions

The inherited FKC-017 catalogue contained 3,060 contexts and 172 relation types up to coordinate permutation. The learner searched a fixed language of short clauses over comparisons between coordinates and carrier values. It generated 3,002 semantically distinct predicates. A predicate entered the inherited shared theory if it held on at least one orientation of each of two distinct source relation types and if the primitive preserved its models. The search admitted 298 shared rules. Direct certification of the entire grammar found 326 individually valid rules.

The learner characterized the 23-state anchor by the conjunction below. Variables refer to the four coordinate positions in their archived order.

1. `x1 = 2 or x4 = 0 or x1 = x4`
2. `x1 = 0 or x2 = x4 or x3 = x4`
3. `x1 = 1 or x4 = 0 or x2 = x3`
4. `x2 = 2 or x4 = 0 or x1 != x3`
5. `x3 != 0 or x4 = 0`

Independent evaluation verified equality between this conjunction and the old relation on all 81 carrier tuples, and primitive closure on all 529 ordered pairs of its models. Only the first displayed clause is itself primitive-closed. Even using every eligible individually closed clause leaves 27 states, four more than the exact relation. The grammar can express the distinction. Requiring each clause to be independently preserved removes that possibility.

The preserved predicate has a deduction beyond the observed bases. Whenever each generating tuple satisfies it, the output of any term over those tuples satisfies it. The proof follows from closure under the original primitive and induction over terms. This is a necessary condition for arbitrary generating bases. Exactness of the anchor description concerns that specific 23-state relation.

## E2. Learning from distinct inventory relations and transferring to fresh bases

The learner froze the clauses before drawing 256 new generator bases. These were equally split between rank three and rank four. Of the new cases, 255 had exact relation types absent from the inherited material. The learner used applicable predicates to exclude impossible outputs and reused a 64-node term derivation prefix to witness positive outputs. It certified completeness only when these upper and lower bounds agreed.

| Knowledge controlling the upper bound | Exact certificates | Upper bound matched closure in hindsight | Extra states in upper bounds |
| --- | ---: | ---: | ---: |
| Inherited extensional relation intersection | 51 / 256 | 61 | 2,321 |
| Shared individually closed clauses | 83 / 256 | 106 | 307 |
| All individually closed clauses from primitives | 108 / 256 | 134 | 253 |
| Native direct closure | 256 / 256 | 256 | 0 |

The first three rows use the same inherited positive term witnesses. The entire grammar could be certified from the primitive without mining the source catalogue, and its extra rules improved this control. Discovery from inherited observations helped relative to extensional reuse, while the requirement for prior corroboration had a measurable opportunity cost.

Among the source-supported clauses, 113 contributed exclusions across multiple previously unseen relation types. For example, `x1 = 0 or x2 != 2` held on an orientation of 26 distinct source types and contributed exclusions on 123 new types. Such a rule applies whenever each generator satisfies the disjunction. The proof applies even when the new relation differs from every stored relation.

## D1. Building new compounds from pairs of distinct relations

The learner constructed the tightest conjunction in the grammar jointly consistent with the observations in each pair of incomparable source types. It retained a compound when its whole model set was primitive-closed, its type was absent from the source inventory, and it ruled out states still allowed by all individually preserved clauses applicable to that pair. Independent replay checked all 14,706 source pairs and all retained proofs. It recovered 707 distinct compounds up to coordinate permutations. The number of clauses per description ranged from three to twelve, with a median of six.

A new 128-case cohort excluded all E2 generator bases up to the registered equivalences. It contained 127 cases of unseen source relation type. The three arms again used the same constructive positive witnesses.

| Knowledge controlling the upper bound | Exact certificates | Upper bound matched closure in hindsight | Extra states in upper bounds |
| --- | ---: | ---: | ---: |
| Shared individual clauses | 40 / 128 | 49 | 175 |
| All individually closed clauses from primitives | 52 / 128 | 61 | 138 |
| Shared clauses plus the new compounds | 73 / 128 | 87 | 68 |
| Native direct closure | 128 / 128 | 128 | 0 |

Compared with all individually closed clauses, the compound arm gained 33 exact certificates and lost 12 on different contexts. Its upper bound was smaller in 49 cases, equal in size in 57, and larger in 22. Eighteen compounds contributed actual exclusions on multiple unseen relation types. Of the 73 complete certificates, 72 concerned relation types absent from the prior inventory. Closure of a compound justifies its negative claims even when the accompanying witnesses leave completeness unresolved.

## Computational accounting and limits

For E2, median elapsed shared theory acquisition was about 857 ms. The same grammar built directly from primitives took about 121 ms. With knowledge acquired and inputs supplied, delivering the shared upper and witness bounds took about 57 ms elapsed. Fully determining those same 256 relations by direct closure took about 34 ms. The shared end-to-end path with experience construction took about 1.08 s, or 1.27 s with native source recomputation charged. The shared clause syntax occupied 2,680 JSON bytes. Cached truth masks took 7,057 bytes and the witness prefix took 395 bytes. Reusing the full source material in every coordinate orientation would retain 65,761 bytes of extensional masks in the recorded encoding.

The single D1 diagnostic took about 1.75 s elapsed, including about 1.19 s for synthesis and 266 ms for applying transported compounds. The estimated path with inherited acquisition charged took about 2.91 s. Direct closure on the 128 supplied bases took about 16 ms median. The compound descriptions used about 20 kB of clause ID lists plus the grammar catalogue. The experimental cache for their orientations used about 336 kB of serialized masks. The archive records CPU, elapsed, sample ranges where repeated, and independent assessment separately. CPU granularity makes short-stage elapsed times easier to interpret.

Some exact certificates were established on new bases without running closure there. They still used constructive term witnesses for positive states and finite model checks to establish induction at acquisition. The demonstrated gain is a stronger and reusable account of why combinations are impossible, with a cost above direct closure in this algebra. The FKC-017 residual orbit and negative symmetry finding remain archived. The twelve tables remain a separate diagnostic for future work.

[Registered protocols](registry/) · [Independent readout](results/summary.json) · [Reproduction and handoff](RESUME_HANDOFF.md)
