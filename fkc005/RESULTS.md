# FKC-005 results

The fixed learner built and used new computational tools in Murskiĭ once its abstraction process could inspect constructions before normalization. The tools made more functions constructible under a small expression budget. A subsequent episode used the inherited library, but showed no further tool construction or parent-relative generalization. The preceding Murskiĭ storage diagnostic was limited to 12 short arms.

## Supporting diagnostic · compiled rules and decision memory

All arms received the same active equation theory and used four CPU seconds, including restoration. They factorially retained the archived compiled rules R and decision memory M from FKC-004. The table counts exact decisions preserved from the originating checkpoints after live recovery, summed across the three paired histories.

| Retained state | Arity four, out of 259 | Arity five, out of 227 | Arity six, out of 265 |
|---|---:|---:|---:|
| Equations alone | 161 | 165 | 232 |
| Equations and R | 258 | 224 | 264 |
| Equations and M | 161 | 163 | 231 |
| Equations, R and M | 258 | 226 | 264 |

The 161 old IDs reached from equations alone were the same IDs reached with M alone. Carrying R preserved 97 additional old decisions within the tested budget. Adding M to R preserved two additional arity-five decisions in one lineage, with no additional arity-four or arity-six retention at the end. Some decisions were lost even with both components following restoration and continued learning. R here means the portable active set. Its pending completion work is not part of the saved checkpoint. These outcomes identify operational dependence under this budget, with room for slower reconstruction and for different effects in other lineages. [Registry](registry/E1_OPERATIONAL.json) · [Decision IDs](results/e1_summary.json) · [Learner records](results/e1_learner_raw.zip)

## E2 · Autonomous construction and use of tools

The FKC-004 archives recorded 52 abstraction calls, zero installations and zero semantic redundancy rejections. Each arm started below the concept cap. That localizes the observed failure upstream of semantic admission. The old logs do not identify whether a particular candidate failed recurrence, token accounting, or the description-length threshold.

FKC-005 compared three arms from primitives alone. CANONICAL scored a corpus of normalized class representatives. EXPERIENCE scored recent internally generated terms before normalization and could install a concept. SHADOW scored the same kind of raw experience without installation, and also scored normalized terms at the same decision point. The intervention kept the stock fragment extractor, approximate MDL threshold and semantic filter. A fixture confirmed identical admission and score between the native and instrumented canonical implementations in all three world signatures. No evaluator functions, examples or target concepts entered the learner.

| World | Experience-arm tools across seeds | Arity-four reference functions newly constructible in two calls, per seed | Registered experience effect |
|---|---:|---:|---|
| Murskiĭ | 3 / 3 / 3 | 102 of 350 eligible | Yes |
| R3_11 | 0 / 0 / 0 | 0 of 10,992 eligible | No |
| NAND | 2 / 2 / 2 | 0 of 287 eligible | No |

All canonical runs admitted zero tools. In Murskiĭ, all three learned operations qualified in all three experience runs. Independent execution verified the tables and representative live traces. The agent applied the tools as closure operators, and the trace credited them with 6, 10, and 19 additions to its observed semantic classes per seed. Exact held-out enumeration found 102 savings within the reference range and four functions outside the four-call primitive reference. SHADOW found admissible raw candidates at four decision points per seed where the normalized corpus yielded none on the same state. It provides evidence that what survives into the concept corpus matters.

In NAND, one learned operation was applied in live construction and let a two-call program reach 55 functions beyond the four-call primitive reference in each seed. It missed the registered criterion, which credits only functions inside that reference range. R3_11 had one logged abstraction call per arm. The raw corpus yielded 82 recurring fragments at each of those calls, with zero token-accounting rejections. The best raw score was about −17.50 bits against the unchanged +16-bit threshold. In this case recurrence existed, but the fragments failed the scoring gate. The paired seeds share deterministic parts of the exploration, including the identical R3_11 scoring inputs at those callbacks.

These are changes to the available operations and to bounded construction. A learned operation is defined by existing operations, so its body can always be expanded. It changes what fits within an expression budget while preserving the full mathematically expressible function class. The measured operation savings do not by themselves establish execution speed or memory efficiency. No run recorded a nondefinitional equation involving a learned tool or a definition that used another newly constructed tool. The native UNFOLD mode makes tools available to construction but expands their names during inference. This can erase the vocabulary that would let the system organize facts explicitly around those tools. [Registry](registry/E2_CONSTRUCTION.json) · [Headroom](results/headroom_preflight.json) · [Tool and use audit](results/e2_summary.json) · [Learner records](results/e2_learner_raw.zip)

## E3 · Tool inheritance and the next construction episode

The Murskiĭ successor inherited the three E2 tools without the earlier nondefinitional theory, compiled rules, decision memory or experience corpus. A paired control started from primitives. Both used the same experience-based learner for 14 CPU seconds at arity four. Before choosing the endpoint, the evaluator found 1,835 arity-five functions per lineage that the parent tool library could not construct within two calls but a primitive expression could construct within four.

The successors used all three inherited tools to reach new observed classes, with 135/154/156 per-tool class additions across the three histories. These counts may attribute an expression to more than one tool. Both arms admitted zero new tools, established zero explicit new relations involving the inherited tools, and gained zero functions on the parent-relative held-out set. The inherited-tool runs reached 202/232/238 classes compared with 348/348/348 for the primitive controls within the same allocation. Each arm received only one abstraction callback. The experiment establishes live reuse of available tools and gives no evidence of compounding tool construction at this exposure. [Registry](registry/E3_TOOL_INHERITANCE.json) · [Parent-relative headroom](results/tool_transfer_headroom.json) · [Readout](results/e3_summary.json) · [Learner records](results/e3_learner_raw.zip)

## Research decision

The fixed learning loop is sufficient for autonomous tool formation and use in the tested Murskiĭ conditions, provided the abstraction mechanism sees its own pre-normalization construction experience. Its ability to organize those tools into a growing vocabulary of relationships remains unestablished. The strongest experiment to pursue next is to give agents matched opportunities to develop and test relationships among their existing learned tools, while retaining the origin of successful compositions through normalization. An independently qualified parent-relative task should measure new capabilities created by those relationships. The current evidence gives no reason to tune the rewriting engine or relax the concept threshold as the next research objective.

Measured learner CPU was 49.75 seconds for the storage diagnostic, 379.50 for concept construction and 84.61 for inheritance. The storage readout used another 45.02 CPU seconds, and both concept readouts together used about 1.19 seconds. All results are exploratory, with paired seeds and task choices declared in their registries.
