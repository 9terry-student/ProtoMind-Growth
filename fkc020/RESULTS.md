# FKC-020 results — Cumulative knowledge construction capability

ProtoMind reused a procedure learned in one experience to complete a new proof in a later experience. Across four acquisition blocks, the same retention policy produced gains and losses on fresh bases. The experiment supports local constructive transfer. It does not establish a durable advantage over fresh construction.

## One learner with four knowledge conditions

Each of three lineages ran 64 training episodes with the same fixed constructor and 24 primitive applications per episode. The intervention crossed initial access to 24 inherited constructive recipes with retention of newly constructed recipes. An empty reset arm and an inherited frozen arm could construct witnesses locally, with no memory updates between episodes. Their retaining counterparts could carry forward short terms that had produced new witnesses. Each replay intermediate counted against the same budget as local exploration.

The learner generated three candidate bases per episode and chose the largest gap between its demand-driven upper bound and the projection witnesses. Across 192 episodes, the selected experiences contained 2,211 reachable states beyond the projection seeds. The first sampled alternatives contained 1,527. Selection found strictly more reachable states in 122 episodes. These are independent exact counts after the native run. The same selected schedule was used by all four arms, so the benefit of obtaining richer experiences is distinct from the effect of retaining recipes.

Probe bases were reserved before training. The same 128 bases were used at every checkpoint, half rank three and half rank four. Probe results never updated the learner. All except one probe–lineage combination had an exact relation type absent from that lineage's selected training bases.

## Transfer at the registered work budget

At 24 applications, the empty reset control certified 77 of 128 cases and the inherited frozen control certified 74 at every checkpoint. The numbers below are complete constructive certificates.

| Training lineage | Empty and retaining, blocks 0–4 | Inherited and retaining, blocks 0–4 |
| --- | --- | --- |
| 20021 | 77 → 80 → 82 → 75 → 74 | 74 → 75 → 75 → 80 → 77 |
| 20047 | 77 → 77 → 79 → 79 → 79 | 74 → 78 → 75 → 75 → 79 |
| 20063 | 77 → 77 → 79 → 79 → 75 | 74 → 79 → 78 → 78 → 75 |

Updating inherited recipes improved the final result relative to freezing the same initial recipes in all three lineages. The net gains were 3, 5, and 1 certificates. Against the empty reset control, the final differences were 0, +2, and −2. Empty retention also fluctuated and surpassed reset at the endpoint in one of three lineages.

The matched 48-application comparison gave the empty reset control 101 certificates. Its retaining counterparts finished with 95, 90, and 90. Updating the inherited bank finished with 88, 91, and 92 versus 91 for the frozen inherited bank. The benefit from updating inherited recipes at 24 applications therefore did not persist uniformly at the larger tested budget. The cohorts are shared across the three lineages and the counts should be read as paired fixed-environment comparisons.

## An acquired procedure enabled a new construction

In lineage 20047, the learner discovered the term `f(x4, f(x1, x1))` in episode eight and retained it. On reserved probe 112, replay produced the tuple `(0,0,1,2)`. A subsequent primitive composition with generator `(1,2,1,2)` produced `(0,0,0,2)`. That completed an eight-state certificate in 20 paid applications. Fresh reset construction witnessed seven states in 24 applications. Independent replay verified both the source recipe and the new downstream product.

The prefix diagnostic explains why this kind of transfer need not yield net progress. At the last 24-application checkpoint, the inherited retaining arms reached 110–181 distinct state occurrences that reset missed at the same paid replay prefix. They also left 219–264 states from the corresponding reset prefixes uncovered. Each arm later constructed states with recorded replay ancestry that reset still missed at the full budget. Replay changes which hypotheses become reachable early, and the opportunity cost can outweigh that benefit.

The demand-driven upper bound exactly matched direct closure on 126 of 128 probe bases. The three excess tuples on the remaining two bases are archived. They demonstrate that the perfect retrospective match observed in FKC-019 does not extend to all fresh bases. Complete certificates in this phase required witnesses for every upper-bound state or independent evidence in the local ledger that the witnessed set was already primitive-closed.

## Computational accounting

The measurement window per arm was five CPU seconds. All arms fit within it. At the last 24-application checkpoint, prepared-basis reset probes took about 4.2 ms elapsed for 128 bases. Other arms took 6.1–7.0 ms. These partial searches used precomputed upper bounds. The earlier exact closure implementation took 17.0 ms median. Exact closure through the same local kernel took 14.3 ms and completed all cases. The matches in work budget did not imply a latency advantage for replay over reset.

Including common experience generation, training, and final probe startup, individual paths cost about 0.55–0.56 s elapsed before charging prior acquisition. Reconstructing the inherited proof scope and prefix directly from the primitive took about 129 ms, bringing inherited paths to about 0.68–0.69 s. Storing the initial bank used 193 JSON bytes, with subsequent bank payloads and full execution evidence reported separately. The reported cold charge excludes the unused factor catalogue. The prepared-basis controls solve the probes and do not perform the study's acquisition schedule.

The experiment isolates one contribution of acquired knowledge. A portable proof term can serve as an intermediate step in a new proof, and the gain is observable against a budget-matched reset control. Inductive bounds helped the fixed learner construct richer questions. The tested policy of retaining recent short recipes did not reliably convert these capabilities into continued overall progress. The data support investigating when the learner should use its available constructive knowledge while preserving fresh construction as a strong control.

[Registered protocols](registry/) · [Independent readout](results/summary.json) · [Reproduction and handoff](RESUME_HANDOFF.md)
