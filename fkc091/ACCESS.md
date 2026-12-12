# What the short-term counts miss

These are exploratory checks on the disjoint 54001 and 54007 pilot histories only. They neither add to the mature votes nor establish a recommendation for changing the learner.

## Raw rows omit cache reads

We reconstructed the P321–324 sampled episodes from the earlier random state, recorded survival policy, paired application ledger, repeated stack signatures and batch updates. No new training was performed. The complete final policy tables, surviving floating-point weights, random state, discovery order, step, episode and push totals agree. This is a deterministic reconstruction, not original per-action telemetry. See retrospective/episodes.py and opportunity.py.

* Across 53,221 and 25,917 steps, respectively, 23,005 and 11,221 episode applications matched ledger rows. Of 155 and 164 new values, 126 and 120 appeared before the last period. Not one of those 246 was reconstructed as an operand in a later period of this interval. One in 54001 was returned again. This does not rule out later use, use in the same period or roles outside episode execution.
* Among results first stored in P10–280, 556 and 485 different nonactions *were* reconstructed as operands in the new interval. The older population is much larger, so this contrast is not an age-effect estimate.
* Comparing only first stored recipes was misleading. In 19 and 13 screened cases the first recipes would together require more than five leaves, yet many alternatives were already available. Demanding a genuine minimum-cost drop after birth left just two candidate productive shortenings per history. In one of each pair the eighth step appears to create a new value followed by a further new value at step nine. The two other ninth steps respectively abstained and returned an older value. These are candidate histories, not independently established first productions: the passive stream did not originally log the precise in-step insertion order.

## A specific access boundary

At P324, each history has two primitive actions plus 36 acquired ones. The configured promotion schedule is four names per period for the first nine periods and none afterward. Apply the system's own current compact-relevance prefilter to top-of-stack discoveries, excluding named actions and restricting to births after P9. Of 6,639 and 8,493 such values, respectively, **1,144 and 1,759** require all five leaves even in the best route through the recorded library. Both minimization algorithms agree. No recorded row used any of these 2,903 local entities as an operand. Many shorter ones are unused too (1,391 and 2,138). The latter numbers prohibit explaining every unused case by the same constraint.

The structural point is conditional and precise. A five-leaf tree occupies the full stack horizon, leaving no room for a sibling. This rules out the corresponding observed-tree route to a further application, not a yet undiscovered shorter expression or a different use of the same knowledge. No implication about rejection, invalidity, or the need to discard any particular result follows. See retrospective/bottleneck.py and results/posthoc_pilot_bottleneck.json.

## An unsuccessful refinement of the comparison

A closed head-normal form with n initial binders, head variable at level j and k arguments has a head signature (j,k−n). An outer eta contraction removing one unused final argument preserves this pair, and reductions inside arguments do not alter it. We tried grouping unresolved controls by this necessary signature. Only 103 of 344 residuals exposed a head within 60,000 traversal units. Even after matching the resolved signatures, there were just 203 pilot targets left against 241 unclassified residuals. No positive bound followed. This post hoc probe does not affect the registered comparison; see retrospective/partial.py.
