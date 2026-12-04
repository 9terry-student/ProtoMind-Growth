# FKC-004 results

The stock ProtoMind agent reorganized autonomously acquired SQUAG knowledge into smaller active theories that recovered all sampled capability from equations alone. In the harder Murskiĭ lineage, operational capability improved after learning, but both equation-only reconstructions lost part of it. Inheritance did not meet the registered criterion for superior later generalization.

## E1 · Successor lineages

All 36 arms completed across 12 paired lineages. **INHERIT** continued from the knowledge constructed in FKC-003's arity-four episode. **ANCESTOR** started from its immediate predecessor with an equal successor allocation. **REALLOCATE** started from the predecessor and spent the measured cost of the earlier episode at arity five. All three arms used the same stock agent and had no access to the external assessments.

The primary endpoint counted true arity-six workload pairs that the archived parent and all three bootstraps missed, then tested which of those pairs each successor joined. Arity refers to the available variables in the workload. The registered signal called for at least four additional joins over both controls in at least two seeds of a world. No world met it.

| World | Common eligible pairs, seeds 0/1/2 | INHERIT gains | ANCESTOR gains | REALLOCATE gains |
|---|---:|---:|---:|---:|
| SQUAG | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| R3_11 | 6 / 7 / 11 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| R3_12 | 3 / 4 / 6 | 0 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Murskiĭ | 12 / 12 / 12 | 3 / 7 / 3 | 5 / 7 / 3 | 6 / 7 / 6 |

All three Murskiĭ arms developed new sampled decisions beyond the shared starting knowledge. INHERIT lost 0/0/1 old decisions relative to the parent. Each control lost 1/2/2. REALLOCATE gained more previously unavailable decisions in two seeds. This is a preservation and generalization trade-off within the tested episodes. In R3_12, two seed blocks lacked the four-query headroom the primary threshold required, so that world could not meet the registered signal. SQUAG started at the workload ceiling.

Soundness checks accepted all snapshots and decision outputs. The small-model audit found zero beyond-parent witnesses for 121 newly recorded active primitive equations. That leaves the entailment status of many R3 and Murskiĭ additions open. In SQUAG, the independently verified Hall model again satisfied every ancestor checkpoint and violated a law in every parent checkpoint. Among the successor controls, it refuted 12 retained new active equations in ANCESTOR and 12 in REALLOCATE, counted across seeds. Those laws were true in the target and genuinely extended the respective ancestor's theory. The counts include repeated discoveries across histories.

SQUAG INHERIT recorded no new equations and reduced the active theory from 12/12/10 to 3/5/3. It removed all four decision memory entries in each seed and retained every sampled decision at arities four, five and six. Its compiled rule set grew from 43/44/42 at bootstrap to 65/64/64. Its native arity-five certificates were 0/3, versus 1/3 for ANCESTOR and 3/3 for REALLOCATE. The smaller theoretical description came with a larger compiled procedure and no demonstrated certificate advantage. Across all worlds the direct single-law subsumption test found zero cases of one new active law subsuming two different archived active laws. The learner formed no new concepts in these runs.

### Why the SQUAG theory could stop expanding

The evaluator found the four standard medial Steiner equations directly in every archived parent and the first three in every ancestor. For completeness, the Toyoda–Bruck representation writes a medial quasigroup over an abelian group in affine form. Commutativity equates the coefficients and idempotence removes the offset. The Steiner involution forces the common coefficient to be minus the identity, and idempotence then implies (3x=0). Every resulting algebra is a vector space over the three-element field with operation (x*y=-x-y), so each identity of the three-point target holds coordinatewise. This establishes completeness of the parent primitive equational theories. It leaves the learner's ability to infer their consequences as a separate question. [Affine Steiner representation, §2](https://doi.org/10.1016%2Fj.disc.2016.08.022)

After compaction, several standard basis laws survived only as demoted records. A separate bounded completion search recovered all four from the final active equations alone in all three INHERIT runs. It began with empty R and M and used the existing completion implementation. This post hoc result supports preservation of the full primitive theory alongside the independent Hall evidence for the earlier extension. The registered learning runs received neither the basis nor the Hall model. [Basis check](results/squag_basis.json)

[E1 registry](registry/E1_LINEAGE.json) · [Per-seed readout](results/e1_summary.json) · [Learner records](results/e1_learner_raw.zip) · [Independent assessment records](results/e1_assessment_raw.zip)

## E2 · Reconstructing capability from the active theory

All six pairs completed. Both arms cleared the final INHERIT checkpoint's compiled procedure and decision memory. **ALL_RECORDS** kept every stored equation including demoted records, and **ACTIVE_ONLY** kept active equations and definitions. The stock learner had six CPU seconds per arm including restoration and could build fresh rules and memory.

| World | Equations supplied, ALL_RECORDS → ACTIVE_ONLY | Old decisions lost by ACTIVE_ONLY relative to ALL_RECORDS | Old decisions lost by ACTIVE_ONLY relative to original checkpoint |
|---|---:|---:|---:|
| SQUAG | 12→3 / 12→5 / 10→3 | 0 / 0 / 0 | 0 / 0 / 0 |
| Murskiĭ | 41→25 / 41→24 / 37→21 | 0 / 0 / 0 | 30 / 35 / 32 |

Both worlds met the registered parity criterion with smaller input in three of three seeds. SQUAG recovered all 288 positive query decisions per seed already at bootstrap, after approximately 1.05–1.08 CPU seconds of setup and native recompilation. Murskiĭ lost 97 of 259 original arity-four decisions in ACTIVE_ONLY and 98 in ALL_RECORDS. Both lost some arity-five and arity-six decisions too. The contrast isolates the effect of retaining demoted records under shared erasure. It leaves the individual contributions of compiled rules and decision memory open.

[E2 registry](registry/E2_STORAGE.json) · [Per-seed readout](results/e2_summary.json) · [Learner records](results/e2_learner_raw.zip)

## Cost, limitations, and next decision

E1 used 495.33 learner CPU seconds against 474.14 allocated. An indivisible operation exceeded allocation by up to 4.77 seconds. INHERIT cost 153.84 successor CPU seconds plus 42.14 historical parent seconds. REALLOCATE used 190.39 successor CPU seconds. E2 used 73.41 learner CPU seconds. The independent readouts used approximately 215 worker CPU seconds combined. The first E1 assessment invocation halted before any lineage was scored because the R3_12 arity-six workload was sparse. A locked amendment extended the same deterministic draw stream and preserved all learning output and scoring thresholds. [Preserved assessment error](results/workload_generation_failed.txt)

The promising scientific question is which portions of an autonomously formed working procedure are recoverable from its theory, and which need durable operational state. A small factorial intervention retaining R and M separately in the Murskiĭ lineage would isolate that distinction. Another discovery comparison should qualify headroom on unseen tasks and a reachable theory-extension witness for each world before fixing thresholds. The current evidence supports work on continuity, measurable construction, and organization within the same domain using the stock mechanism.
