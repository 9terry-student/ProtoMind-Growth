# FKC-079 | Three observed links did not reliably predict the fourth after matching

**The main hypothesis failed.** Five histories show an unadjusted advantage for the three-link pattern. Only three meet the registered condition after comparing encoders with equal observed degree at the same decoder. Four were required. In one history the direction reverses even under the most favorable assignment of unknowns. The appearance of a useful neighborhood is not the same as a rule guaranteeing compatibility.

## Scope

Private branch research/protomind-fkc-079-compatibility-forecast, exact parent 95f5d6033df140133fdb2932ab97c28d6d13c5f0. Locked at 98e240ab74a7efad0a1d520cf741b7b6157cb9dc (143 pinned dependencies). The scored table was separately committed at 2f6d636c79f009cfb8e8017555623c1dd5cb6d70, digest 111c71c6850ae71d049e377e2e5ada08470b2eae041ce06ed87c694da79f3603, before any P316 continuation. For the disjoint calibration and the exact finite family see registry/PILOT.md and registry/SCOPE.md.

Starting from previously learned split identities, ask whether D(E(x)) = x when three other pairs are already present: D(A(x)) = x, C(A(x)) = x and C(E(x)) = x. Work within each history separately. The motif means at least one such choice of A and C. Exclude every literal split previously recorded in this factorization, including inactive proofs and alternate spellings with the same factor normal forms. This does **not** exclude instances of more general rules, which may already be known without a matching literal cut. No encoder, decoder, motif, example, goal or reward was given to the learner.

## Complete table at P312

The two candidate columns show verified identities / combinations; parentheses give unknowns. Confirmed negatives each have a concrete differing earlier input. The last interval is the exact weighted contrast in percentage points, rounded for display. It is a worst-case allocation of unknowns, not a confidence interval.

| history | active edges (D × E endpoints) | motif | no motif | shared strata / weight | matched advantage, pp |
| --- | --- | --- | --- | --- | --- |
| 54101 | 71 (60 × 13) | 24/224 (3) | 4/485 (3) | 56 / 123 | −0.51 to +1.75 |
| 54113 | 137 (95 × 31) | 52/657 (9) | 13/2,144 (65) | 104 / 268 | +1.31 to +7.86 |
| 54121 | 73 (57 × 13) | 24/243 (3) | 3/419 (3) | 55 / 72 | +1.85 to +3.29 |
| 54133 | 52 (41 × 14) | 6/106 (1) | 14/410 (5) | 33 / 57 | −6.27 to −3.10 |
| 54139 | 108 (81 × 20) | 38/484 (3) | 10/1,023 (37) | 146 / 206 | +4.26 to +9.49 |
| 54151 | 31 (28 × 6) | 0/40 (0) | 0/97 (0) | 5 / 5 | 0 to 0 |

Across the six separate tables, 6,332 combinations yielded **188 verified missing identities, 6,012 concrete negatives and 132 unresolved**. All 188 also had independently verified proper reverse witnesses. These counts are sums over histories, not global semantic deduplication, independent trials or a learned knowledge count. The 144/1,754 versus 44/4,578 raw identity counts are not the registered question. Match separately within each history by D and the number of active decoders already known to accept E. Each common stratum gets weight proportional to its smaller side; all its rows contribute to the rates. No earlier cut had unknown factor identities.

## Sensitivity and explanation

| history | no matching | D only | E and degree of D | D, degree of E, size of E |
| --- | --- | --- | --- | --- |
| 54101 | 9.27 to 11.23 | 9.73 to 11.41 | 14.00 to 17.27 | −0.40 to 1.52 |
| 54113 | 4.28 to 8.68 | 3.74 to 8.76 | 7.34 to 10.01 | 1.45 to 8.21 |
| 54121 | 8.44 to 10.40 | 13.72 to 15.15 | 9.35 to 11.94 | no overlap |
| 54133 | 1.03 to 3.19 | 2.01 to 4.05 | 2.92 to 6.16 | −0.43 to 4.62 |
| 54139 | 3.26 to 7.49 | 2.58 to 7.49 | 5.15 to 7.35 | 2.56 to 7.39 |
| 54151 | 0 | 0 | 0 | 0 |

The answer changes with which combinations remain comparable. In 54101 a single encoder that ignores two arguments accounts for all 24 raw motif positives; none of them enters the primary matched comparison. In 54133 only 2/57 motif rows versus 6/104 comparison rows in overlapping strata were verified identities before weighting, with 1 and 3 unknowns. Graph geometry alone is too coarse here. No sensitivity result replaces the registered verdict.

The algebra offers a more specific insight. In a family of encoders that simply ignore r inputs and return x, the position of the decoder's remaining arguments completely determines whether recovery is possible. A proof and the exact scope are in retrospective/README.md. This was derived after examining the data. It accounts for 61 of the 188 identities and agrees on all 577 tested combinations within that family. It is an analyst's explanation, not an unregistered success criterion or a generalization claimed on behalf of the model.

## What the learner actually expressed in the next review

All six native P312 to P316 continuations passed new-interval replay. Of 62 factorization sites in the new proof tape, 27 distinct proper ordered pairs remained after within-world deduplication. Twenty had appeared earlier. Four involved a decoder not seen in this role; two involved a new encoder in this role. Exactly **one** was a missing pair from the sealed table, a motif positive in 54121. No unfactorable unknowns were omitted in the new census. These are pairs, not distinct equations: the same identity may have more than one internal cut.

The one hit was a shared abstraction, event 20, supported by two recorded applications on local tools 17 and 21. The latter was completed in P314. Its exact new unary spelling was

    (8 (12 x)) (6 12) = x.

The missing pair had four three-edge paths. There was no direct ordered expansion premise for this extraction, it did not enter the expansion list, and it was not active at exit. **Post hoc**, the earlier active book already contained

    (8 (12 x)) y = x

from an iterative lift at P40. Set y = (6 12) to obtain the entire new equation in one substitution. The general law was carried, explicitly exposed and remained active. Its two free variables were kept distinct in the independent mathematical checks. This proves an older one-rule explanation exists; it does not prove that this rule caused the particular extraction, non-admission or pruning. There is no basis for claiming the learner used a graph forecast or gained a fundamentally inaccessible behavior. See retrospective/observations.json.

Conversely two equations with factors outside the forecast vocabulary did survive and occupy subsequent explicit parent slots. Event 23 in 54121, 3 (35 (30 x)) = x, supplied three such roles; event 32 in 54133, 8 (31 (32 x)) = x, supplied five. These are actual uses within their birth review. Their presence is not a delayed cross-review use and does not imply all eight returns were new functions. No after-the-fact enlargement of the forecast population was made.

## Resources and verification

Native acquisition used 450.67 summed worker CPU seconds, independent new-block replay 675.48 and the recorded follow-through assays 1.59. The detached mature table used 15.02 summed CPU seconds. These are not elapsed time or all-in resource comparisons. We observed 3,530 new application rows, 434 verified successful law-feedback rows, 176 extractions, 3,225 expansions and 1,083 revision records. The inherited post-revision callback made 576 visits, including 367 bounded unresolved. It can change the pool.

Core and its inherited execution path remain unchanged: pure S/K under FKC-057's repair of the FKC-055 harness with FKC-054 additional review and FKC-072 provenance observation. This is not unassisted stock Core. No routine historical reruns were used. The detached normalizers and independently implemented controls are same-investigator verification, not an external reviewer. All work remains private with publication held.
