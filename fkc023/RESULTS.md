# FKC-023 results — From an action law to a generative term family

ProtoMind turned the FKC-022 anchored action law into an exact generative description of the same algebra's term operations. At full rank six the representation does not store term-family members. It supports both constructive membership and certified nonmembership. It leaves the family's cardinality open.

## E1. A second structural discovery

The learner used the earlier certified merge to order each carrier fiber. A value has level one when it is the upper element of a two-element fiber, and level zero otherwise. The learner then varied both anchors and both fiber values. It tested which features suffice to determine the result level. The three available observations were the two operand levels and the result level of composing the bare anchor values.

All 25 feasible carrier cases were checked. All eight Boolean input patterns occurred. Each of the seven proper feature subsets had a counterexample. The unique table on all three features was conjunction. The earlier action law was thus useful as a basis for defining the observables in the new law. The hypothesis search and its permissible features were supplied by the experiment. The choice of sufficient inputs and their truth table were determined by native evidence.

The primitive-only arm reconstructed the FKC-022 action and obtained the same second law. Its two construction steps took about 0.20 ms elapsed in the recorded run. Reopening the inherited archive and inducing the law took about 1.47 ms together. A projection-only source lacked a verified action. Reconstructing the structural prerequisite was cheaper than authenticating the stored one in this setting.

## E2. Exact constructive membership without a term catalogue

Each ordered pair of variables has an interaction mask. At an observation coordinate that mask records whether composing the two bare projections stays at the upper level of the first one's fiber. The learned conjunction makes a term's support the intersection of its root's availability mask and the masks for all interactions in its syntax. An interaction joins the heads of its two child terms in the learned argument order.

Every edge of the resulting directed graph is reachable from the term's head. This follows by induction on syntax. Conversely, take a rooted reachable graph and choose a spanning arborescence. At each tail, compile its tree edges using recursive operands. Compile its remaining edges using the corresponding leaf variables. The resulting primitive term realizes exactly the graph and its support. Edges also enforce the availability of both endpoint levels, as follows by applying the learned law to bare projections. Cycles need no recursion in the primitive expression.

For a query and a proposed head, retain only interactions that preserve every requested live coordinate. Take all those edges reachable from the head. That maximal graph yields the smallest possible support among admissible graphs because more edges can only remove live coordinates. If this support still contains a requested low coordinate, the head is impossible. Otherwise the graph gives a primitive witness. Testing every head makes the procedure exact for full membership and partial completion in this algebra. It gives a characterization by a finite grammar and a proof of completeness, with no cardinality calculation.

At full rank six the 36 interaction masks and six root masks occupy **3,864 bytes of packed bit payload**. This figure excludes Python objects, coordinate maps, the small learned law, and per-query witness artifacts. No member table is retained as part of the representation.

| Same-algebra query set | Primitive witnesses | Certified nonmembers |
| --- | ---: | ---: |
| Full six-argument originals | 48 | 0 |
| Full six-argument one-coordinate edits | 0 | 48 |
| Original 12-coordinate restrictions | 48 | 0 |
| Edited 12-coordinate restrictions | 35 | 13 |

Every full edit remained compatible with its generating head at the value level. Its rejection required a structural obstruction. The unchanged FKC-022 capped primitive and factored enumerators witnessed 43 and 30 of the original full queries, respectively. They again reached the common 75,000-state limit. The remaining queries were undecided by those incomplete inventories. They were refuted or witnessed by the graph procedure without resuming enumeration.

Independent verification checked all primitive witnesses, each head obstruction, and all 2,187 possible tables on a seven-coordinate calibration. Direct closure found 18 members there, exactly matching the graph method. Independently reconstructed complete FKC-022 families supplied 7,706 full rank-five and 1,944 generated-field positive checks. For all 48 partial query pairs the independent primitive closure agreed with the graph answers.

## D2. Further conditional discoveries and their transfer limit

The learner used only the first 32 full-edit refutations to construct head-specific implications. Such an implication states that if an operation's support contains its premise coordinates, it must also contain the target coordinate. The generative procedure checked each proposed deletion of a premise. It constructed **33 independently verified deletion-minimal implications**, with one to five premises and a median of two. This required 1,171 native structural queries. Projection witnesses establish that their premises are feasible.

On the last 16 frozen scenarios those learned implications excluded zero eligible heads and decided zero edited queries. All the exact graph certificates were still available. The generative representation supported a further knowledge acquisition step. This small set of locally extracted implications failed to transfer to the held contexts.

## Cost and interpretation

The graph constructor took about 3.7 ms elapsed, excluding source acquisition. All 192 native graph questions took about 28.3 ms median and returned primitive witnesses of at most 36 binary nodes or checkable obstructions. The reused-field timing control computed exact closure once for each of the 48 distinct partial fields and served both queries from that closure. It took about 621 ms median elapsed. The graph answered those same pairs in about 1.9 ms after about 3.8 ms setup. These times are for the recorded implementation and fields. They do not give a lower bound on other exact algorithms. The independent assessment separately checked the learned laws, query traces, reused-field cost and prior exact families.

The practical advance is an exact way to construct and refute six-argument term tables without keeping a complete extensional inventory. The cheap cold reconstruction and the failed transfer of short implications qualify the cumulative claim. The full six-argument cardinality, dominance over other generative algorithms, and sustained benefit of accumulating these local laws remain open.

[Research audit](TAKEOVER_AUDIT.md) · [Registrations](registry/) · [Independent readout](results/summary.json) · [Reproduction](RESUME_HANDOFF.md)
