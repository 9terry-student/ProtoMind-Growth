# Historical spelling and the six closed overlaps

These are explanatory checks, **not preregistered FKC-074 success conditions**. The first part reads only the FKC-073 records and is retrospective even though it uses data originally collected as a confirmatory cohort. The second part describes the P284–P296 opportunity measurement after the original score was fixed. Neither output is available to the learner.

## Why three earlier spellings became seventeen

The [earlier diagnostic](registry/LEGACY_FINDINGS.md) bound some variables to their recorded closed arguments and left the rest as bare variables. That is sufficient for some examples but cannot recover a variable *inside* a binding. Here we also allow the replacement of a recorded binding by an open subexpression of the observed new law. A replacement is accepted only when the following hold:

1. There is an actual attributed rewrite of G, and the linked ground support of H is exactly H(a), up to interchange of equality sides. All these H have a single variable.
2. Each binding in the recorded rewrite of G is left intact or replaced by an open subterm u(x) of H such that u(a) is **literally the original binding**. Substitution must recover the exact old equation on the recorded event. No arbitrary new entity assignment is permitted.
3. After generalizing that substitution, the two open sides of the old rule must be identical to H, up to symmetry, after collapsing **only closed applications already successfully recorded before the feedback interval**. No open application is rewritten. Each collapsed application is independently validated on decoded S/K terms.
4. A second forward checker parses the equations separately and reconstructs both open sides from only the listed earlier rows, the prior tool meanings, and the original native bindings and observer receipts. It does not import the opening search, its matcher or its quotient function. Both checks are by the same investigator.

| Earlier cohort | Seed | Earlier anchors | With exact certificate | No certificate in this finite scope |
|---|---:|---:|---:|---:|
| Pilot | 54001 | 4 | 4 | 0 |
| Pilot | 54007 | 8 | 3 | 5 |
| Mature | 54101 | 5 | 2 | 3 |
| Mature | 54113 | 13 | 5 | 8 |
| Mature | 54121 | 5 | 3 | 2 |
| Mature | 54133 | 3 | 2 | 1 |
| Mature | 54139 | 12 | 5 | 7 |
| Mature | 54151 | 0 | 0 | 0 |

The mature result is **17 of 38**, containing the original three, with fourteen additions. Each of the seventeen has a forward, root-level recorded rewrite as witness. Among the 49 attributed rewrite-step records, 40 ground-preserving openings were tested, all with the necessary closed application receipts. Earlier pilot result: **7 of 12**, including both previously identified cases. The two cohorts are not pooled. The earlier ruling on syntactic novelty and threshold support has not been changed.

Five of the seven mature anchors that supplied another same-review proof have such a certificate. These five account for nine of the eleven corresponding proofs (five expansion and four extraction). The other two supplied one expansion and one extraction. This cross-tabulation joins exact seed and child keys in confirmatory_prior_frame with confirmatory_historical_grounded_spelling; it is not evidence that the nine conclusions themselves are old.

### A binding with a variable in the middle

For 54113, a previously proved G says ((29,18),z) = z. At P275 the recorded argument was z = (2,(28,16)). The linked H says ((0,13),(2,(x,16))) = (2,(x,16)). Keep the context of the recorded argument and open only 28 as x. The old cache already identified (29,18) and (0,13) with entity 4 at zero-based rows 3515 and 2258. Both precede the P272 cutoff of 57,319 rows and the feedback row 57,902. The same substitution x = 28 recovers the exact recorded binding, not just a semantically equal value. The old statement therefore gives this particular new one without any additional open rewrite.

A positive is a certificate for an available prior spelling, **not a claim that the learner performed this generalization or represented the alias explicitly**. The other 21 lack this particular certificate. Multi-step explanations, nested contexts not represented by an open subterm, other rules and other bindings are not excluded. They are not 21 proved independent discoveries.

## The sole active case: all six candidate overlaps lose every variable

At P284, P288, P292 and P296 the anchor H of lineage 54121 was already marked processed. Of 13, 30, 8 and 14 size- and delta-eligible partner entries, the locked overlap counts were 1, 5, 0 and 0. The [explicit post-lock readout](results/confirmatory_opportunity_explanation.json) shows that **all six unifying paths produced closed pairs**. Four also exceeded the ten-node side limit. These are overlapping reasons, not ten failures. They are potential mathematical overlaps in the measured first-round family, not six successful constructor outputs or evidence about every operator.

For instance write C = (14,15) and D = (19,C), so H is (D,x) = C. At P284 one partner was ((4,11),(y,y)) = ((18,19),y). Matching (y,y) to (D,x) forces y = D and x = D. The two sides of the potential pair become ((18,19),D) and ((4,11),C). No variable remains. The mature null cannot be explained by the law being absent at the input boundary. It also is not evidence of a lost *open* critical pair in this measured window.

## How to reproduce without changing the original outcomes

Use the same Python environment as [the main audit](REPRODUCE.md), an empty scratch directory D and cohort C. For each seed s in the registered C list, run `python3.13 -B -m fkc074.legacy_grounded_spelling C D s`, then omit the seed once to aggregate. Repeat that sequence with `fkc074.spelling_check` using the same D. The cohort names select the old records, not new acquisitions. The exact script SHA-256 at both historical passes for the opening search was e52b1d94a9bbc9e36f541a2df630beea3e72bfcb3c97ecd3a44aaa7996c08a30. To recover the six paths from the original P284–P296 trace, use `python3.13 -B -m fkc074.opportunity_audit PACK_DIR REPORTS_DIR OUT_JSON` on the verified per-seed pack and reports. More exploratory examples, explicitly limited to old pilots, are in [retrospective](retrospective/README.md).
