# FKC-015 results

ProtoMind generated its own counterexamples, repaired some failed premises, and used certified repairs in wider deductive proofs. Giving its construction policy feedback about prior premise failures did not outperform matched unguided mutation.

## E1. Native probe construction

The learner received the FKC-014 recovered-vocabulary proofs and executable definitions. It independently constructed ternary operations, identified permutation orbits, and tested every enrolled premise applicable to each new operation. The pilot gave productive native counterexamples in all lineages. The main experiment used disjoint native seeds and equal 1.25-second process CPU budgets.

| Policy | Newly constructed permutation orbits | Distinct premises falsified | Distinct premises falsified on essential operators |
| --- | --- | --- | --- |
| Direct sampling | 7 / 8 / 7 | 15 / 14 / 9 | 13 / 10 / 4 |
| Uniform parent mutation | 9 / 9 / 9 | 19 / 13 / 19 | 13 / 9 / 6 |
| Premise-guided mutation | 9 / 9 / 9 | 19 / 13 / 19 | 13 / 9 / 6 |

The guided and uniform mutation arms tied on the primary endpoint in all three lineages. Uniform mutation did outperform direct sampling on the all-orbit endpoint in two lineages. Direct sampling found one more essential-premise failure in lineage 1. The guided arm made fewer draws than uniform mutation in all lineages and did not gain final coverage. At the 512-draw checkpoint both mutation arms still had identical distinct failure counts within each lineage. This comparison gives no evidence for retaining the tested feedback weighting. It isolates a fixed feedback rule on a small finite search space, with no inference about general targeted exploration.

The native probes give actual counterexamples to extending the premises. They do not remove the original inventory-scoped evidence or invalidate the logical chaining operation.

## E2. From observed repair to complete finite scope

Learner repair used the fixed direct-sampling trace only. It proposed 8 / 6 / 5 additional premise guards before seeing the full term universe. Each selected repair excluded every observed failure, retained support on at least two original operator orbits, and included a supporting operator newly found in live probing. Conditions identical to their own conclusion's signed evidence were excluded. The original claims and their original scope remain preserved.

The native procedure closed the three projections under the original primitive operation. Its successive set sizes were 3, 12, 51, 64 and 64. An independent scalar implementation produced the identical set of 64 oriented ternary tables and verified all primitive expression witnesses. There were 16 permutation orbits and 37 tables essential in all arguments.

This is a domain certificate. Every enumerated table has a term witness, so the generated set is contained in the ternary term operations. Conversely it contains the projections and is closed under primitive application, so structural induction puts every ternary term operation in that set. Consequently an independently verified implication with sufficient support holds over every operation in its stated domain. An essential-only claim is restricted to the essential subset. Arbitrary ternary operations or other algebras lie outside the certificate.

| Scope | Original premises certified | Original premises refuted | Repairs certified | Repairs refuted |
| --- | --- | --- | --- | --- |
| All ternary term operations | 17 / 87 | 70 / 87 | 8 / 19 | 11 / 19 |
| Essential ternary term operations | 25 / 87 | 62 / 87 | 11 / 19 | 8 / 19 |

The eight all-domain repairs distribute as 3 / 4 / 1. Two also apply to an essential orbit absent from the original and E1 evidence. The essential-only analysis certifies 5 / 5 / 1 repairs, of which five reach such an unseen essential orbit. The eleven all-domain failures are retained with exact witnesses. Local consistency after native repair did not guarantee exact broader validity.

## D1. Composition with certified premises

Starting from the FKC-014 proof graph, the native follow-up selected already certified premises and substituted certified repairs wherever the original premise failed on the candidate domain. Combining a compound premise and its verified unary link carries forward any additional guards. It does not check the direct conclusion to select a proof. Independent re-execution confirmed the two premises, the matching middle proposition, support, and the whole resulting conclusion.

| Scope | Certified compositions | Unguarded predecessor refuted in same scope | With supporting new essential orbit |
| --- | --- | --- | --- |
| All ternary term operations | 4 | 3 | 1 |
| Essential ternary term operations | 6 | 5 | 1 |

The scopes overlap and the rows must be read separately. In three all-domain cases, earlier learner-generated counterexamples led to repaired premises, those premises earned full-scope certificates, and the learner composed new guarded consequences whose unguarded predecessors failed in that same domain. This demonstrates further deductive use of newly scoped knowledge. It does not establish a proof over arbitrary operator tables or pretend the chosen guard is the unique or simplest explanation.

## Cost and scope

E1 used 11.25 process CPU seconds across nine matched arms, with all proof testing, restoration, selection and construction charged live. The independent test recorded 81–120 applicable premise instances per arm. For E2, measured native repair took 0.016 seconds per lineage, closure 0.016–0.031 seconds, and scope checking 0.031–0.047 seconds. Independent verification of the main studies totaled 0.375 seconds. D1 construction is below the host timer resolution. The prior concept and proof construction costs are inherited from the authenticated FKC-014 and FKC-013 records. Peak memory and performance for larger arities were unmeasured.

In this small ternary domain, exhaustive closure was cheaper than the open-ended probing allocations. The result motivates computing closure as a control when feasible, not assuming a general advantage of exhaustive enumeration. No learning rule, criterion or architecture was adapted. Future work can investigate where native probing is effective when full closure is expensive and how a learner can characterize valid scopes without exhausting them.

[Probe registry](registry/E1_PROBES.json) · [Scope registry](registry/E2_CLOSURE.json) · [Main readout](results/summary.json) · [Certified composition](results/d1_composition.json)
