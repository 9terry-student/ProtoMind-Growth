# Two reasons not to equate loss of a key with loss of a capability

These analyses are separate from the prospective fork votes. simulation.py was motivated by the disappearing contextual rule in the 54001 pilot. The consumer-role analysis began with the P320–324 example in FKC-081 and inspection of the P324 disagreement inventory. LEAD.md was timestamped after the new workers had started but before the 54113 archive receipt and assessment. It is not registered evidence.

## One new equation can implement an entire old family of moves

For an open rule L → R, treat its free labels as rigid in the subject being inspected. If one remaining rule maps that exact L to R at a site by matching its **own** pattern variables, it follows by substitution and closure of rewriting under application that it can implement every instance of this old step in every larger context. It need not be chosen by a priority implementation. The reverse implication holds on open terms: use the empty context and identity substitution. This is a property of the directed presentation, not an extra assumption about how S/K functions generalize.

simulation.py tests only missing keys on the old forks. RULES_SIMULATED means every disappeared key in a particular witness has a universal one-step substitute. SOURCE_PATH_ONLY means every specified old transition survives but there is at least one failed whole-key substitution. STEP_UNAVAILABLE means some particular step cannot be reproduced in exactly one step. In the latter two categories a longer reconstruction is not excluded. The retrospective counts cannot supply the missing literal keys required in H1/H2.

## A structural observation about an apparent operator family

In one history let u and x be free labels; let A and D denote closed expressions over that history's named tools. Check laws

    u (A x) → (D u) x.

On the 12,476 earlier online rules from P324, all strict in tree-node count, 66 have that exact form. Of these 34 occur in 54113, 3 in 54133 and 29 in 54139. Every A in those 66 is represented by an application of two names, computes K at the beta-eta normal form, and is used with the same single D **within each history**. D itself computes λu.λx.u (λz.x). This is a common mathematical role, not common entity numbers or any transfer between histories.

Consequently these 66 statements need not be 66 separate functions. Setting u to identity in the equality shows A x = D I x, hence A = D I extensionally. Conversely fixing A as K forces D by abstraction over the two free arguments: it equals λu.λx.u (K x). This fixes the semantic role without predetermining which tool encodes it.

**Size condition.** With application nodes, variables and tool names costing one node each, the two sides cost |A|+4 and |D|+4. If A is an application of two names, it costs three nodes. A strict reduction in this particular form then requires |D|=1, hence a single name. Conversely, when such a name exists the schema has a valid length-seven to length-five representative. The converse is about representability, not whether the learner will find or retain it.

| history | minimum size of D over old names | count of this online schema | certified two-name K terms | certified two-name D terms | unresolved two-name terms |
|---|---:|---:|---:|---:|---:|
|54101|3|0|73|3|194|
|54113|1|34|84|8|188|
|54121|3|0|38|4|197|
|54133|1|3|50|9|136|
|54139|1|29|79|8|194|
|54151|3|0|72|4|227|

All 36 individual names in each world were resolved by both interpreters. All six had a certified two-name D and a two-name K. The minima are exact for this language: the absence of a suitable single name can be checked completely, binary application admits no two-node word, and there is an explicit size-three witness. Of 7,776 ordered applications of pairs of old names, 1,136 were unresolved within the mathematical limits. Pair counts are therefore lower bounds. Each history can express the relevant role, yet in three it cannot be the shorter right side of **this exact schema for a two-name A**. For example in 54101, u ((4 12) x) = ((0 20) u) x is mathematically valid but has seven nodes on each side. No observed active balanced equation matched that pair-to-pair projection/consumer template in any of the six under these checks.

This says nothing about longer A, a different schema, multi-step access, future naming, causal necessity of a particular tool, or whether naming a new tool would help learning. It is a limitation of the stated representation of a particular true relation in a strict directional list. No modification, new tool, intervention or forced simplification was made. See vocabulary.py, threshold.py, their JSON records and consumer.py.
