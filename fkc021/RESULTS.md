# FKC-021 results — Contextual use and endogenous experience

Giving fresh construction a short head start made the same 24 previously discovered procedures more useful. The learner also acquired contextual judgments about replay from its own trials and used those judgments to select new experiences. The learned selectors changed behavior measurably. Fixed deferred replay and the existing theoretical-gap experience rule remained strong controls.

## E1. Scheduling the same constructive knowledge

The learner went through the original witness agenda for the first third of each budget. Deferred replay then had up to a further third, with unused work returning to the same agenda. Every unique primitive pair application counted. The early-replay arm used the same inherited bank and replay cap before fresh construction. The fresh arm used no recipes. Independent exact closure checked all 128 reserved contexts. The 64 rank-three and 64 rank-four bases were sampled separately from training and the isolated pilot.

| Prepared probe method | Exact certificates at 24 applications | Exact certificates at 48 applications |
| --- | ---: | ---: |
| Fresh construction | 76 | 93 |
| Early replay | 79 | 95 |
| Deferred replay | 84 | 103 |
| Perfect fresh/deferred choice in hindsight | 84 | 104 |
| Direct exact closure | 128 | 128 |

At 24 applications, deferred replay gained eight exact certificates over fresh construction, with no losses. It gained eight and lost three relative to early replay. It improved the exact count at both ranks. At 48 applications, it gained eleven and lost one relative to fresh construction. It used 2,774 paid products across the 128 cases versus 3,084 for fresh construction. The improvement establishes that the previously acquired recipes can support better bounded construction under a different fixed schedule. The deferral rule itself was supplied by the experiment.

The stronger exact coverage did not come primarily from downstream compositions with replay-dependent operands. The deferred arm recorded one such new exploration state at 24 and zero at 48, versus 35 and 46 respectively with early replay. Ancestry counts describe the construction route. They do not measure net usefulness. Early replay had more such ancestry and completed fewer certificates.

## E2. Using acquired contextual knowledge to choose experiences

The learner compared fresh construction and deferred replay on the same internally selected bases, forking only after their shared initial prefix. It recorded whether replay improved exact completion or, when exactness tied, increased the number of witnessed tuples. A nine-neighbor classifier used projection, early-construction, uncertainty, and already-proved recipe information. Its acquisition policy sought experiences near a disagreement about replay usefulness, with distance and abstract upper gap as secondary criteria. No reference closure was available during training.

Each acquisition policy chose 192 cases across three lineages, with four successive acquisition cycles per lineage. The independent replay counted the following outcomes.

| Experience selection | Cases favoring replay | Cases favoring fresh | Informative paired cases | Paid products including all candidate prefixes |
| --- | ---: | ---: | ---: | ---: |
| First generated basis | 51 | 3 | 54 | 7,665 |
| Largest theoretical upper gap | 87 | 10 | 97 | 9,383 |
| Acquired contextual evidence | 63 | 7 | 70 | 8,167 |

The learned experience policy changed 92 of 192 choices relative to the upper-gap rule. It improved on taking the first sample in the number of informative comparisons. It produced fewer informative comparisons than the upper-gap control, including per paid product. The selected experiences had 1,546 reachable tuples beyond their projection seeds, versus 1,323 for the first sample and 1,898 for the upper-gap policy. The advantage of the upper-gap policy here concerns actual evidence about when acquired knowledge helps, as well as the number of reachable states.

At the final 24-application checkpoint, local gates trained under either the upper-gap or knowledge-conditioned experience rule produced 84 certificates in every lineage. The knowledge-conditioned gates chose deferred replay in 119, 122, and 124 of 128 contexts, skipping only cases neutral under the recorded utility. All same-evidence global gates chose deferred replay on every case. At the larger budget, the frozen knowledge-conditioned gates finished with 103, 99, and 98 certificates. The strongest fixed method finished with 103. The 24-application oracle ceiling was already 84, and at 48 a perfect fresh/deferred selector could add only one certificate. This limits what a more complex gate could establish on these particular experiences and actions.

The experience policy acquired judgments about possible uses of an existing proof bank. That bank remained frozen to isolate the effect of contextual knowledge and acquisition choices. These experiments do not establish continuous development of new proof procedures.

## Exactness, cost, and scope

The demand-driven upper bounds matched independent closure on all 128 reserved bases in this experiment. They still did not supply constructive witnesses. FKC-020's two previously observed loose upper bounds and three unreachable allowed tuples remain intact. Every exact certificate required either a witnessed upper set or exhaustion of the local primitive products.

Standalone timing used the same selected action without cloning the agenda for a sibling experiment. For 128 cases at 24 applications, median elapsed time was 4.3 ms for fresh witness construction, 6.0 ms for early replay, and 7.1 ms for deferred replay with upper bounds already prepared. Constructing those bounds took 12.5 ms. Median combined time was 19.5 ms for deferred replay and 30.9–31.1 ms for the learned gates trained with knowledge-conditioned acquisition. Exact closure took 14.6 ms through the matched kernel and returned every witness. The end-to-end acquisition and final probe measurements were approximately 0.71–0.73 s elapsed per lineage and policy, or 0.84–0.85 s with the prior reconstruction charge.

The best fixed schedule made existing constructive knowledge more useful under both bounded work settings. Learning contextual selection added overhead and did not outperform that fixed schedule. Within this algebra and action family, the small oracle gap and cheap direct closure give little reason to tune the same gate further. The usefulness of acquired knowledge in generating genuinely different discovery opportunities remains open.

[Registry](registry/) · [Independent readout](results/summary.json) · [Reproduction and handoff](RESUME_HANDOFF.md)
