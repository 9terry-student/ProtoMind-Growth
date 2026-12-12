# FKC-089 | The equations alone identify what many opaque tools do

**A dictionary starting with no assigned meanings recovered 181 of 216 local name occurrences from the earlier active equations. Only 46 could be recovered directly. The other 135 needed one or more intervening deductions. The resulting terms correctly specified new values on applications the system had not yet tried.**

These are consequences of actual learned equations under an analyst's background semantics of applicative lambda terms modulo beta-eta equality. The system did not receive the decoder, the tests, or their answers. We do not infer that the system itself executed a decoding algorithm. The 216 entries are six local alphabets of 36, not 216 globally different functions.

## What was actually learned, and what can be inferred from it?

In FKC-088, a small presentation of S and K could already be recovered but every examined child re-expressed an older action. Here no role such as a copier or a selector is sought. From an equality T x₁ … xₙ = E with distinct formal arguments, infer T = λx₁…xₙ.E once the components of E have been determined. This is valid by abstraction, congruence and eta for a closed head T. In particular, **T may have an identified meaning even when it is a compound of names neither of which has yet been identified**. A later equality can then use T to identify one of its own parts. See registry/ALGEBRA.md for the proof and the restriction on what failure to decode means.

The mechanism made one lexical choice of warrant in each synchronous round, without looking at answers. The inputs were the literal active equations, alphabet size and budget only. An independent implementation checked the syntax choices and meanings, and actual S/K identities were opened only after the whole prediction table was frozen. The earlier active set and the executable reducing snapshot were decoded separately.

History | Active equations | Direct + later | Online only | Earlier IDs reachable from direct names | H1
---|---:|---:|---:|---:|---
54101 | 1,111 | 8 + 20 | 21 | 1,060 | yes
54113 | 7,833 | 8 + 25 | 31 | 1,033 | yes
54121 | 1,367 | 8 + 24 | 29 | 2,054 | yes
54133 | 1,539 | 7 + 23 | 26 | 628 | yes
54139 | 5,289 | 9 + 26 | 33 | 1,243 | yes
54151 | 629 | 6 + 17 | 12 | 400 | no

**H1 passed in 5/6** against a minimum of two histories. The within-history cutoffs were 27 of 36 identified and 18 of the entire 36 indirect. History 54151 missed both, and even the best history left one name unresolved. No reported active name disagreed with its actual implementation. The online-only dictionary contained 152 names across the six histories, a subset of the active identifications in each. Between three and five synchronous rounds made additions to the named alphabets. This is not evidence that the 35 remaining names are inherently unidentifiable.

## The prediction was conditional on an actual application

All decoded single-name pairs already had earlier receipts, including possible unsuccessful ones. For each ordered pair of decoded names whose result d was not a decoded name, keep the earliest successful receipt for d. At both root orders pair d with each decoded single name, excluding every root with **any** previous receipt. The receipt supplies the address of the input d. It does not supply the predicted answer: that is computed from the three earlier denotations alone. Before any continuation the exact domain and answers were committed, including 7,413 unresolved terms among 20,006 possible roots.

For the control, close the first-round names under **all** earlier successful recorded applications to a fixed point, without a depth limit. Having an input outside that set rules out every all-recorded construction of that input from those names alone, not arbitrary computation from S and K. Novelty of the outcome is a different test: both the identifier and the closed meaning must be absent from the whole previous inventory. The mathematical predictions are terms, not guesses about future identifier numbers, choice of interaction, success or time.

History | Sealed roots | Forecast limits | Tried | No native value | Checked match | New value | New and outside control | H2
---|---:|---:|---:|---:|---:|---:|---:|---
54101 | 1670 | 635 | 28 | 8 | 20 | 2 | 0 | no
54113 | 1580 | 654 | 25 | 4 | 21 | 2 | 0 | no
54121 | 6042 | 2264 | 71 | 20 | 51 | 9 | 6 | yes
54133 | 3870 | 1081 | 64 | 10 | 54 | 12 | 8 | yes
54139 | 4346 | 1730 | 83 | 27 | 56 | 11 | 7 | yes
54151 | 2498 | 1049 | 28 | 9 | 19 | 4 | 3 | yes

**H2 passed in 4/6**, with two required. Of 3,448 new raw rows, 299 intersected the table; 3,149 fell outside it. Of 20,006 sealed roots, **19,707 were never attempted** in this interval. Among the 299 attempted, 78 returned no native value. All 221 successful applications had a prior non-null answer and passed the checks. There were no mismatches, unresolved successful intersections, or unsupported inputs among them. Thus 221/221 is a conditional consistency result for exact consequences that were actually observed and evaluated, not a general prediction success rate.

Of the 221, 181 yielded old meanings and 40 yielded meanings not present in the corresponding prior inventory. 199 checked interactions had an operand outside the direct control. Intersecting those two requirements left **24** qualifying new values. All 24 were distinct within their respective histories, first seen at the observed result row, with that same pair stored as the formation pair, though the last two facts were not required to vote. The two largest earlier active inventories do not settle either result: 54113 had the largest but no H2 witness, while 54151 had the smallest inventory, failed H1, and passed H2.

## Example chosen after scoring for its short derivation

In 54133 call local names 6, 16 and 21 D, B and G. Their warrant equations, all active at P352, were first proved at P4, P72 and P344 respectively:

    D x = x (x x)           B x y z = x (y z)            G x = (D x) x

The last equation gives G x = x (x x) x using the first. The earlier receipt at zero-based position 3,739 made (B B) entity 475. That is an address; the answer below uses no result attached to the root. Application associates to the left:

    ((B B) G) x y z = B (G x) y z = (G x) (y z) = x (x x) x (y z).

Forecast 1,139 stored this as lllaaa2.a2.2.2.a1.0. for ordered IDs (475,332). There were 14,287 earlier closed values. At P356, row 60,625 returned the exact term for a new entity 14,412. The earlier direct-only closure cannot reach 332: it contains 475 via B B, but at least one input is outside. No further receipt used this new value in the 40 rows that remained. The newly discovered equation for G was an earlier premise for this **analytic** deduction; there is no recorded successful native feedback rewrite at this example row.

## Descriptive checks, not additional votes

The forecast-limit versus native-outcome table is useful for seeing what was and was not tested. Of 78 attempted roots with no native value, 71 also had no bounded prediction and seven had a supplied prediction. No interpretation of these nonreturns as observed negative values or as proof of divergence is justified.

A separate follow-up on the 24 H2 values found 19 with a later attempt as an operand, 16 with a later successful application and three used in a first formation of another new ID. In each of the three the next ledger row was that formation: 54121 positions 62,359→62,360, 54133 positions 60,317→60,318, and 54139 positions 57,923→57,924. Two of the 24 original rows had an uncached rewritten execution in the successful feedback log; three values had later successful feedback as operands. An absent feedback record is not a proof that no rule was considered.

**None** of the 24 values had a successful later use in a different period within this short horizon, although 19 were produced before P356. Adjacency can reflect evaluation of an enclosing expression in the same computation; it is not demonstrated retention, deliberate selection, a new theorem or causal dependence on a learned rewrite. See retrospective/follow.py and results/posthoc_receipts.json for the exact link and censor accounting.

## What the experiment does not establish

The result separates latent information in learned relations from actual exploration. Given exact premises and a sound deductive interpretation, agreement in a completed comparison is a consequence of those assumptions. What was not automatic was how many names would be determined, whether the system would attempt any qualifying pairs, or whether any such answers would still be new. No result establishes that access would have been impossible with another representation or unrecorded S/K computations. The six continuing histories and correlated applications do not yield an independent-sample significance claim.

All six mature P352→356 originals and corresponding new replays passed. The mature intervals used 447.14 worker CPU seconds for acquisition, 1,012.35 for replay and 5.06 for the new assay. Sealing the earlier table used 44.78. Originals occupy 28,474,792 bytes excluding pilots. The observer recorded 419 successful feedback rows, all checked, including 386 using earlier actual open proofs. There were 576 supplemental reviews, 334 unresolved and one modification. This is the repaired FKC-057/055 runtime with 054 supplemental review following stock revision and 072 observation. Stable pure S/K Core was untouched, but the process was not unassisted stock revision. The alternative parser, lambda normalizers, primitive machine and negative controls are independent implementation checks by the same investigator, not external review.

The P312→316 disjoint pilots 54001 and 54007 do not vote. See registry/PILOT.md for calibration, results/confirmatory_verification.json for exact outcomes and RECURSION.md for a separate pilot-only mathematical lead.
