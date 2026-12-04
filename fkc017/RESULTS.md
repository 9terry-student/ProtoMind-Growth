# FKC-017 results — Local descriptions and global realizability

ProtoMind constructed an exact quaternary realizability certificate from a joint context of 18 input assignments chosen from the ambiguity in its inherited candidate family. It then derived four-input rules that accounted for 125 of the 137 locally consistent nonterms. Argument relabeling explained none of the remaining 12 tables, which form a single orbit. The full joint certificate and the partial rule theory have different scopes of sufficiency.

## E1. Choosing observations that make a global certificate possible

FKC-016 supplied a complete family (H) of 660 tables assembled from compatible ternary views. Its completeness means every genuine quaternary term operation lies in (H). FKC-017 extracted only the native candidate artifact from that phase. It chose each assignment by how many otherwise indistinguishable candidate pairs it separated. The choice used no term-membership labels and stopped when every candidate had a unique observation signature.

For a chosen list (S) of inputs, write (e_S(f)) for the vector of a table's outputs on those inputs. Restriction commutes with componentwise primitive composition. The closure of the four projected variables on (S) therefore equals the restriction of the full quaternary term universe. If a candidate's signature is absent from the closure, the candidate is impossible. If it occurs and its fiber in (H) is a singleton, the projected term witness realizes the candidate on all inputs. Realizable signatures shared by multiple candidates leave the learner with an unresolved choice.

The learner acquired an injective key on 18 of 81 inputs. It certified all 523 term operations and excluded all 137 nonterms. The independent evaluator replayed each constructive term witness on all 81 inputs. The first five prefixes supplied no resolved candidates. At width six the learner had three positive certificates, sixteen exclusions, and 641 unresolved candidates. At width seventeen sixteen candidates still shared realizable signatures. The joint observation process therefore exposed where its current representation left the answer ambiguous.

At the same 18-input width five fixed random orders each excluded zero nonterms and left 612–629 candidates unresolved. Continuing the fixed orders until injection required 73–81 inputs. These are controls in one candidate family. The five seeds explore ordering sensitivity within that family.

## E2. Turning a joint certificate into smaller structural rules

The learner projected its acquired joint relation onto all 3,060 four-input contexts within its key. Forty-nine rules excluded at least one candidate. Together, the rules explained 125 of the 137 exclusions without excluding a term. FKC-016 proved that no primitive-preserving relation of width at most three can exclude these candidates. For the 125 explained here, width four is sufficient and minimal as a separating relation. A width-four bound for the other 12 remains open.

The learner chose four rules from native development failures, then applied them to the held-out argument orbits. They explained 56 of 68 development exclusions and 52 of 69 held-out exclusions. The holdout tests compact rule selection. Its unlabelled candidate tables could already influence the E1 observation key.

An exact obstruction illustrates the joint information. On inputs ((2,2,1,1)), ((2,1,2,1)), ((2,1,1,2)), and ((2,1,1,1)), one candidate proposes ((2,1,1,0)). The learner's rule forbids this combination. Omitting the first, second, third, or fourth output separately admits the term-realizable completions ((0,1,1,0)), ((2,0,1,0)), ((2,1,0,0)), and ((2,1,1,1)), respectively. Each three-input view has a constructive completion. The full proposed tuple has none.

## D1. Testing whether argument symmetry resolves the residual

All four compact rules used the same 23-state relation on different four-input contexts. Native primitive closure regenerated it independently at each context, and scalar replay confirmed its contents. One learned relation accounts for exclusions in four different contexts.

The term language is closed under any permutation of its arguments. Applying all such renamings to the frozen rules left both exclusion sets unchanged. The full family still explained 125 tables across 13 orbits. The compact set still explained 108 tables across 10 orbits. The residual for the full family was an entire orbit, so transporting its existing obstructions could not explain it. This diagnostic holds the learned contexts and relation width fixed. Other four-input contexts may distinguish the remaining orbit.

## Computational accounting

| Workload | Median CPU | Median elapsed |
| --- | ---: | ---: |
| Joint certificate with inherited candidate family | 109 ms | 102 ms |
| Joint certificate with fresh ternary acquisition and gluing charged | 141 ms | 137 ms |
| Direct full-table closure using the same kernel | 125 ms | 127 ms |

The main timing includes selection, primitive closure, and validation through term-proof IDs. The warm path also includes reopening and authenticating the inherited candidate artifact. The cold estimate adds native ternary closure and candidate reconstruction. Prefix diagnostics are measured separately. The native Windows CPU clock is coarse at this scale. The warm difference does not establish a general efficiency advantage, and the charged cold path was slower.

Both exact paths generated 523 states and tested 273,529 ordered primitive compositions. Coordinates per state fell from 81 to 18. The stored closure payload fell from 89,740 to 23,842 JSON bytes. These figures exclude the inherited candidate family of 53,460 output cells and include each path's derivation data. The exact method enumerates the projected states. It avoids full-table closure in the learner while retaining a state for every term operation.

Factoring the exact relation took about 240 ms elapsed and generated a roughly 189 kB catalogue. The four selected rules occupied 249 JSON bytes relative to the context. Rebuilding their masks from the learned input contexts took about 2.1 ms elapsed in the single D1 run. Acquiring those contexts and selecting the compact theory were paid earlier. That compact theory is partial. The complete lifted screen took about 816 ms elapsed and yielded no additional exclusion.

The demonstrated generalization is an exact, constructive characterization of the inherited quaternary candidate space and a reusable four-input structural relation within it. The handoff preserves the residual and the negative symmetry result. Sufficiency outside this scope and the costs of scaling the method remain open.

[Registration](registry/) · [Independent summary](results/summary.json) · [Handoff](RESUME_HANDOFF.md)
