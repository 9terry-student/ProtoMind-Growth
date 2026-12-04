# FKC-007 results

E1 and E2 use the FKC-006 Murskiĭ world, the same three ancestral lineages, and only their own prior discoveries during learning. The comparisons are exploratory. An independently confirmed semantic class is a distinct total function on a fixed set of inputs. Bounded repertoire counts use operation calls, including calls to learned tools. Process CPU separately charges the work behind those calls.

## E1. Tool selection recovered exploration diversity

| Arm | Semantic classes by seed at matched successor CPU | Classes by seed at 32,000 proposals | Executed two-call classes above primitive two-call capacity |
| --- | --- | --- | --- |
| Cold | 5,842 / 6,002 / 6,019 | 3,743 / 3,788 / 3,771 | 0 / 0 / 0 |
| Uniform inherited alphabet | 1,679 / 1,660 / 1,676 | 1,093 / 1,099 / 1,103 | 250 / 250 / 250 |
| Adaptive inherited alphabet | 5,627 / 5,595 / 5,588 | 3,738 / 3,651 / 3,682 | 250 / 250 / 250 |
| Adaptive with relation filtering | 4,324 / 4,377 / 4,215 | 3,738 / 3,651 / 3,682 | 232 / 242 / 228 |
| Cold with ancestor compute reinvested | 7,022 / 7,027 / 7,017 | 3,743 / 3,788 / 3,771 | 0 / 0 / 0 |

- The adaptation criterion passed in all three seeds. Five seconds of successor CPU recovered 93–96% of the cold coverage while retaining the same 250 cheap tool-enabled classes as uniform inherited search. Most new classes under adaptive allocation first appeared in primitive-only expressions. Tool availability was insufficient to maintain diversity when the learner sampled every symbol uniformly.
- Relation filtering skipped 3,176 / 2,171 / 2,849 proposals counted as relational duplicates. All 384 loaded rule instances across seeds and 48 sampled skips were independently checked. The 32,000-proposal class counts matched the corresponding adaptive arm exactly. With CPU matched, filtering delivered 22–25% fewer classes and fewer realized cheap tool-enabled classes. The relational criterion failed in every seed. The result applies to applying this rule set as an online duplicate filter.
- Historical construction and relation acquisition bring the relation arms to 22.84–23.08 CPU seconds per seed, excluding independent assessment. Spending that budget on fresh construction yielded about 7,000 classes with no tool admitted. Adaptive inheritance itself cost 19.02–19.05 seconds all-in per seed. Total coverage and access to short computations therefore support different conclusions.
- No arm installed a concept in any of the 60 stock abstraction windows. The opportunity check found 7,350 functions in the six-variable primitive four-call reference outside each parent's two-call capacity. The live five-variable cold calibration was still gaining classes at 32,000 proposals.

## E2. A behavior-based gate constructed reusable tools

E2 isolated admission from representation. It used the same inherited vocabulary, native fragment extraction, and verified tool installation. It proposed from the first 400 archived executions, then used the next 240 for an internal reuse test. For each candidate, it counted distinct previously unseen functions from the suffix that the candidate made reachable in two calls beyond the frozen parent's exact two-call space. The score subtracts the number of calls in the definition. A strictly positive score was required. This counts one unit of minimum per-function saving, with a definition cost proxy. It does not price table size, distribution of future requests, or time per call. All actual search and admission work is charged separately.

- There were 122 / 107 / 128 distinct eligible future functions in the internal suffixes. Before timing out, RAW selected a nonredundant tool built from an inherited tool in each seed. The tools enabled 39 / 35 / 40 such functions during internal admission. Their stock scores were −58.22 / −58.71 / −48.49 bits against the locked +16-bit threshold. The stock gate installed nothing.
- Independent six-variable assessment found 900 functions per lineage newly reachable in two calls within the primitive four-call reference, and 2,460 new two-call functions per lineage without that reference restriction. Fresh successor search used each installed symbol in hundreds of independently verified class representatives. This is executable generalization across function inputs in one algebra.
- The behavioral admission cost about 2.6 seconds per seed and left less time for successor exploration. RAW obtained 4,114–4,159 classes at the matched four-second successor budget, while STOCK obtained 5,352–5,468. CPU efficiency for downstream work remains unestablished. The result does establish that the stock syntactic compression requirement can reject fragments with independent executable utility even when raw construction provenance and inherited tool names are retained.
- The original RELATIONS arms exhausted admission CPU before reaching their reserved candidates. Their matching tool selections cannot adjudicate whether explicit relational knowledge helped form tools. This incomplete intervention remains in the archive. E2-R1 was registered to test candidates outside the RAW shortlist earlier at an equal per-arm CPU ceiling.

## E2-R1. Relation-derived candidates received a full opportunity

| Arm | Distinct additional relationship-derived candidates tested by seed | Final semantic classes at seven seconds | Fresh two-call classes executed using the new tool, outside the parent's capacity | Six-variable bounded gains |
| --- | --- | --- | --- | --- |
| Stock | 0 / 0 / 0 | 6,038 / 6,045 / 6,030 | 0 / 0 / 0 | 0 / 0 / 0 |
| Raw-experience reuse | 0 / 0 / 0 | 5,392 / 5,290 / 5,314 | 426 / 453 / 394 | 900 / 900 / 900 |
| Relation-assisted reuse | 8 / 8 / 8 | 5,498 / 5,472 / 5,486 | 440 / 478 / 416 | 900 / 900 / 900 |

Both reuse arms completed every one of their 24 candidate evaluations per seed. All 24 additional relation-derived candidates were duplicates of existing tools or primitive operations under the native semantic test. The independent oracle confirmed those equivalences. Both arms selected the same raw-experience composition in each seed. The preregistered relation advantage failed in all three seeds despite realized exposure. Directly mining the endpoints of verified relationships preferentially surfaced equivalent implementations in this particular archive.

Three factors came apart. Adaptive use of known tools helped preserve inexpensive computations without sacrificing most breadth. Scoring an observed composition by future use produced a genuinely useful executable abstraction. The explicit relation record added neither held-out capability nor a CPU advantage once its acquisition was charged. In E2-R1, RAW cost 26.02–26.05 seconds all-in, including acquisition and the E1 episode that generated its corpus. RELATIONS cost 29.86–30.14 seconds. Both behavioral variants yielded fewer fresh functions than STOCK, which spent almost its entire successor budget exploring. The earlier acquisition after FKC-005 is charged to these lineages without allocating a speculative saving to future reuse.

## Interpretation and limits

- Under the stock mechanism, recurrent syntactic encoding savings determined admission before semantic utility could be considered. Rejected candidates were already in the native proposal class and needed no broader term representation or hand-supplied composition. This identifies a specific admission limitation. Other forms of abstraction, such as reusable descriptions of classes of tools or theories of when they compose, remain untested.
- Six-variable exact reach expands the tested input environment within one finite algebra. It establishes bounded executable capability, including a fresh use check, with no evidence of new primitive theory or cross-domain generalization.
- CPU budgets include online restoration, rechecking, palette selection, generation, execution and admission. Historical learning is assigned from recorded process CPU. Independent assessments and archive I/O are separately scoped. No user workload distribution, long-run amortization, or time-to-solution benefit was established.
- Three ancestry-matched seeds from a single world provide an exploratory case study. E2-R1 repairs opportunity with the same E1 corpora, so its agreement with E2 is not an independent replication. The explicit relation tests here cover only duplicate filtering and extraction from the endpoints of archived identities.
