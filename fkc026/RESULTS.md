# FKC-026 results

ProtoMind constructed two kinds of knowledge from executable contexts in the existing three-element algebra. It discovered short programs that distinguish contexts with the same current observations, then constructed exact recurrence laws for the number of traces producing each kind of observable behavior. All three arms, including the primitive-only learner, found the same effective behavioral classes and counting laws. Inherited structural knowledge sped up one local execution stage on this implementation. Its acquisition did not establish an end-to-end or developmental advantage.

## E1. From prior structure to behavioral distinctions

An action composes the current hole value with one of four projections, in either operand position. A word over these eight actions is an executable one-hole context. The starting map is the identity. Each word runs simultaneously for all three starting carrier values at six observation points. The observation is the equality partition of the resulting values at each point. It records which starts have become indistinguishable at the output, so it can forget information about how a later action will behave. The sampled fields are independent of the pilot and use the same foundational primitive.

The fixed learner treats currently equal observations alike and uses differences exposed by a common action suffix to refine them. The retained arm compiled transitions from the authenticated FKC-023 compositional law using a head and a packed level mask. The reconstruction arm induced the same prerequisite from the primitive. The third arm executed the primitive directly and had access to the same refinement and recurrence learners. The independently checked scope includes all word lengths and continuations in this alphabet, across the six tested fields.

| Field seed | Immediate observations | Primitive maps and exact behavioral classes | Factored states before refinement | Discovered split witnesses | Minimal distribution recurrence degree |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26101 | 25 | 40 | 52 | 10 | 9 |
| 26119 | 30 | 48 | 68 | 15 | 15 |
| 26141 | 25 | 36 | 46 | 9 | 11 |
| 26153 | 39 | 80 | 97 | 26 | 18 |
| 26183 | 77 | 155 | 185 | 59 | 19 |
| 26203 | 18 | 25 | 33 | 7 | 8 |
| **Total** | **214** | **384** | **481** | **126 per arm** | **8–19** |

The independent verifier reconstructed all reachable maps and used reverse propagation on state pairs to find shortest distinguishing lengths. Every pair of genuinely different maps with equal immediate observations proved distinguishable by some single action. For example, in field 26203 the primitive arm found that the prefixes `[5]` and `[5, 3]` have the same immediate observation. Appending action `2` leaves two classes of starting values at the third observation point for the first prefix and erases that distinction for the second. The learner's 126 split witnesses per arm validate the observation's limitations. The complete refinement retained every distinct primitive map. It merged 97 aliases in the factored representation, which had more encoded states because different head and level pairs could decode to the same map.

## E2. From behavioral knowledge to exact counts

The learner assigns one count to each initial identity state and advances the distribution across every action for each successive length. Let `T` be the transition matrix with letter multiplicities and `v[n]` the row of counts at length `n`. The learner detects the first exact linear dependency `v[d] = sum(c[j] * v[j], j < d)`. Because `v[n+1] = v[n] T`, multiplying the discovered identity by `T^n` proves it for all offsets. Aggregating over states with a specified observation then gives a count for that observation at any length. The proof applies to the registered context grammar, including distinct letters with the same effect. It neither counts semantically distinct operations nor claims a law for all possible binary term grammars.

All six vector laws had verified degrees between 8 and 19. Certification reconstructed the initial distribution sequence and its dependency, and checked the linear independence of each prefix using rank modulo a verified prime. Independently enumerating words through length four and propagating exact counts gave agreement for all tested lengths. All count methods agreed on 1,712 field, length, and profile combinations, including length 2,048. The raw primitive ablation constructed the same degree and law without using the learned quotient. The effective quotient was the complete raw map graph in these fields. The learned recurrence nevertheless reduced the dimensionality needed for this arithmetic task.

The distinction between the two results matters. A distinction witness is a short executable intervention on two contexts. A count is an arithmetic property of an entire family of words and preserves multiplicities that reachability or existence alone discards. The two activities shared exact transitions and retained observations. Researchers provided the context grammar, observation function, refinement and exact linear-algebra learner. The specific witnesses and numerical laws emerged during execution. The transition from behavioral refinement to recurrence learning was explicitly staged in the protocol.

## Costs and developmental contribution

| Six-field workload | Retained | Reconstructed | Primitive |
| --- | ---: | ---: | ---: |
| Acquire prerequisite | 6.25 ms | 0.28 ms | None |
| Prepare execution and close the graph | 5.68 ms | 5.54 ms | 11.29 ms |
| Refine and construct the recurrence | 62.71 ms | 62.30 ms | 62.27 ms |
| Apply the recurrence at the eight tested lengths | 27.40 ms | 27.25 ms | 27.05 ms |
| **Total elapsed including field sampling** | **102.2 ms** | **95.5 ms** | **100.8 ms** |

The exact sparse matrix control took about 255 ms for the tested lengths on the primitive graph, or 266 ms including raw acquisition and field setup. Direct propagation took about 715 ms after acquisition. The primitive unrefined recurrence took about 100 ms with acquisition and use. The recurrence is a useful measured numerical method on this workload. It reached the same frontier in all arms, and the fast exact matrix and recurrence both answer any finite length in principle. Timings are implementation-specific. Short stages fell within the observed 15.625 ms CPU accounting granularity. The recorded acquisition includes reconstructing or authenticating the prerequisite, with older phases' original development separate. Independent verification is also accounted for separately.

Compact JSON for deploying the graph and recurrence was 62,240 bytes per arm across the six fields. The equivalent raw graphs with kernel labels took 29,797 bytes without the recurrence. These counts omit working memory, interpreter overhead and research traces, which the archive preserves separately. The factorized arm explored 3,848 native transitions versus 3,072 for the raw arm. Packed updates saved local elapsed time despite the extra encoded states. Authentication offset that measured benefit in the retained arm, and primitive-only reconstruction again cost little. Neither the historical prerequisite nor the behavioral quotient was essential for the new counting laws.

The same algebra supported qualitative movement from finite feasibility to executable diagnostics and exact laws over trace populations. Its small reachable state graphs left raw construction a strong control. The outcome separates the utility of the newly acquired counting law from the developmental contribution of the inherited structural representation. Repeating this setup on more observation fields would give little evidence about generality. Broader cumulative capability remains open.

[Takeover audit](TAKEOVER_AUDIT.md) · [Registry](registry/) · [Independent readout](results/summary.json) · [Reproduction and handoff](RESUME_HANDOFF.md)
