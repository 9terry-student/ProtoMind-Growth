# FKC-006 results

ProtoMind used relationships extracted from its own tool-using constructions to guide later discovery of further verified relationships. The strongest result was in Murskiĭ. The relationships extended the agent's explicit organization of its tools. Its inherited decision procedure could already join the confirmed equalities, and the experiments produced no new executable tools or increase in bounded expressive power.

## E1 · From constructions to generalizable tool relationships

The scheduled experiment used the existing agent's sampler, evaluator and concept admission rule on fixed exposure windows. It retained pairs of equivalent pre-normalization constructions, abstracted the operation names into typed placeholders, and tested unobserved bindings. Relations entered this record when the observed result was nonconstant, a learned operator participated, and the expanded sides were structurally different. Every test was checked over all assignments before its result influenced learning. The inherited vocabulary came from FKC-005. Nondefinitional theory, compiled rules, decision memory and evaluator outputs did not enter the live agent in this phase.

| Murskiĭ seed | Confirmed with family-guided tests, out of 96 | Confirmed with flat tests, out of 96 | Multiply supported families extended by guided tests |
|---|---:|---:|---:|
| 0 | 69 | 27 | 17 |
| 1 | 78 | 36 | 13 |
| 2 | 74 | 35 | 13 |

All three seeds met the registered criterion. Family-guided tests confirmed 221 new bindings in the sense of previously untested operator assignments. Of these, 118 involved at least two inherited tools, versus 59 of the flat arm's 98 confirmations. Guided testing concentrated on 13–17 families per seed, while flat tests confirmed laws across 26–35 families. The demonstrated gain is selective extension of known patterns, with a trade-off in breadth.

The same-state audit found that unfolding removed the tool names from all 2,160 observed Murskiĭ relationships. The frozen FKC-005 normalizer joined 2,025 of the observed relationships and all 221 family-guided confirmations. It also joined 95 of the 98 flat confirmations. Carrier-two and carrier-three checks supplied no non-entailment witness for the audited cross-tool subset. These facts support a loss of useful names and group structure in the proof representation. They leave the remaining unjoined equalities unresolved and provide no evidence for further primitive theory extension.

NAND was a boundary control. None of its candidate families had multiple observed bindings before testing. Guided and flat policies made the same decisions and confirmed 82/83/83 bindings. Grouping needs observations that supply relevant variation. [Registry](registry/E1_RELATIONS.json) · [Opportunity preflight](results/opportunity_preflight.json) · [Audited readout](results/e1_summary.json) · [Raw learner traces](results/e1_learner_raw.zip)

## E2 · Relational evidence carried into another episode

Both agents started from the same tool vocabulary and observed relationships. All bindings tested by either E1 arm were excluded. The continuation had 5,869–6,024 unused bindings per lineage before registration. The carried record supplied E1's verified successes and failed tests, while the reset control knew only the original observations. Both used the same active policy and 96 tests.

| Murskiĭ seed | CARRY confirmations | RESET confirmations | Paired gain |
|---|---:|---:|---:|
| 0 | 52 | 45 | +7 |
| 1 | 55 | 48 | +7 |
| 2 | 55 | 51 | +4 |

All three pairs met the registered gain threshold. The carried record supported later discovery on bindings unused by either earlier arm, with matched work and comparable measured branch CPU. Every confirmation in both arms joined under the frozen FKC-005 decision procedure. The outcome demonstrates cumulative learning at the relationship level. It does not establish new primitive theory, a universal identity over all operator assignments, or broader transfer outside these lineages. [Registry](registry/E2_RELATION_INHERITANCE.json) · [Unused-binding preflight](results/inheritance_preflight.json) · [Audited readout](results/e2_summary.json) · [Raw learner traces](results/e2_learner_raw.zip)

## Concepts and representational limits

Four explicit paid abstraction opportunities per arm removed the one-callback limit of FKC-005. Both E1 and E2 offered verified routes to the stock concept scorer. No run admitted a new operation, produced a tool composed from earlier tools, or expanded the parent-relative reference repertoire. The independent held-out check had 1,835 eligible five-variable functions per Murskiĭ lineage and 1,130 per NAND lineage. The best Murskiĭ scores in E1 remained below zero with the stock threshold at +16 bits. These are meaningful nulls for this exposure and this abstraction mechanism.

The learned object here is a verified relationship family with observed positive and negative instances. Its members are more than differences in spelling because definitionally identical sides were filtered out and new bindings were verified independently. Organizing those records made later relationship discovery more productive. A reusable family still needs a mechanism that can turn relational evidence into a new abstraction. The current admission rule scores recurring expression fragments, which does not directly reward a useful pattern that spans several independently built operations.

## Inheritance cost and exploration

In the original FKC-005 inheritance experiment, native completion restarts consumed 6.88–7.31 of the roughly 14 CPU seconds per arm, and each arm reached one abstraction call. At 3,072 proposals per seed with relation recording disabled, the new controlled sampler also produced fewer distinct semantic classes and required more table evaluations when it inherited tools. The coverage loss therefore also occurs in a setting without legacy completion restarts. The sampler changes its distribution when additional operators are available, and these tools can lead to repeated outputs.

| Murskiĭ prefix | Distinct semantic classes, seeds 0/1/2 | Native table evaluations, seeds 0/1/2 |
|---|---:|---:|
| Primitives | 399 / 415 / 426 | 3,042 / 3,160 / 3,119 |
| Inherited tools | 209 / 207 / 202 | 5,133 / 4,891 / 4,971 |

In Murskiĭ E1, charging each counterfactual arm its own common-prefix cost and all present work gave 221 confirmations in 5.19 CPU seconds for family guidance and 98 in 3.47 for flat tests. This includes recording, selection, verification, abstraction and diagnostic overhead. The pair shares the earlier cost of acquiring the tools, 42.08 CPU seconds across the three original FKC-005 Murskiĭ arms. E2 current branches cost 3.69 seconds with carry and 3.73 with reset across seeds. They shared a 2.86-second reconstruction and the already incurred historical relational episode. Across the full recorded runs, including NAND and count-only controls, E1 used 13.86 learner CPU seconds, E2 used 10.28, and independent assessment used 16.48. These costs are measured on one host. Short individual timings are quantized.

## Research decision

Preserving a tool's identity through normalization is useful for learning about it. The experiment demonstrates a second cycle of knowledge construction in the form of tool relationships. Progress toward executable higher-level concepts is still limited by the gap between the relationships the agent can verify and the expression fragments it can promote. A justified next study would test whether the agent can use its verified relational distinctions to choose what to investigate or combine next, and measure meaningful downstream generalization before considering a new abstraction mechanism. The exploration results also motivate testing whether the agent can decide when its own tools add value to a construction.
