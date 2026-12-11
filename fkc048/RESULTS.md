# FKC-048 results

**Integrity passed. Both registered hypotheses were supported.** In six fresh lineages, the final active rule pools still proved all 46 qualifying short deletions under the ordinary Phase 2 search bounds. Cold extraction rematerialized 14 retired laws from pre-boundary observations and none of these from the post-boundary stream alone. The two reference systems remain fixed. The assays were outside native learning.

| Registered criterion | Outcome |
| --- | --- |
| H1, observation stream | Supported in all six seeds. The 14 qualifying incidences occurred under COH18. |
| H2, short deletion | Supported in all six seeds. All 46 cases had replayable proofs from the final P12 active pool. |

## What returned, and how

An eligible original representation came from an actual P12 delete or modify event and was absent from both P12 active and dormant sets. Counts are exact representation incidences within seed and policy, up to variable renaming and equation reversal. A law can appear in several columns.

| Reference | Eligible | Proof from final active P12 pool | Already held in P12 endogenous proof store | Old-only stream proved | New-only stream proved | Full stream proved | Reappeared in native base | Reappeared active |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ERE | 64 | 64 | 25 | 0 | 0 | 0 | 25 | 0 |
| COH18 | 44 | 44 | 28 | 14 | 0 | 12 | 29 | 2 |

The additional 62 cases outside the H2 short-deletion endpoint also had final-active proofs. Twelve deactivation decisions were recorded separately. Of the 46 short deletions, 39 were rediscovered by the final-pool query with two rewrite steps and seven with three. The original delete decision had a witness of at most two steps. This increase shows that sequential revision can change the measured cost of reconstructing an individual representation even when the complete active remainder still proves it at the registered bound.

The cold scans used the same final tools and the same fresh extractor. Their inputs differed only in the successful application-cache rows available to it. All 14 H1 cases were minimized outputs of the pre-boundary scan. The full stream regenerated 11 of those 14 and one additional case missing from both separate scans. The three old-stream outputs absent from the union show that cold extraction can be non-monotone in available observations. This study does not identify which internal choice suppressed each equation. The later-only stream generated other laws but none of the eligible retirements. The empty stream generated no laws. These results concern the supplied extractor and exact representation membership. Tool definitions can still carry earlier information in any stream.

Native return used an incremental store. Fifty-three targets were already present in that store when they left active and dormant use. Fifty-four appeared in a subsequent base. A base appearance alone therefore establishes neither new discovery nor the absence of stored support. Of the 108 eligible original representations, 46 had no later recorded explicit appearance at any measured stage. Two were active again by P24, both after a verified modification at P16. Four others first returned in raw expansion. No observed absence establishes permanent loss.

## Representative mathematical histories

**Retained observations and active inference both supported the same law.** In COH18 seed 48109, the Core deleted `((0,30),v0)==v0`. The final active P12 pool proved it by replacing `(0,30)` with the balanced equivalent `(3,5)` and applying `((3,5),v0)==v0`. Independently, the old-record scan regenerated it by shared abstraction from concrete equations including `((0,30),1)==1` and `((0,30),0)==0`. The new and full cold streams did not emit it. Its exact equation remained in the persistent extractor at P12 and P24, and native extraction listed it at every later refresh without making it active.

**Modification re-established a representation without a cold extraction match.** In COH18 seed 48121, the P12 pool joined `(6,7)` and `(4,13)` at `(5,6)`. At P16 the Core held two laws for `((6,(6,7)),v0)`, with respective right sides `(6,7)` and `(4,13)`. Revision rewrote the common left side of the first using the second and emitted the balanced law `(6,7)==(4,13)`. It stayed active through P24. The equation was absent from the audited P12 and P24 endogenous proof stores and from all cold scans. This is a verified alternative route to explicit availability. No modification intervention was performed.

**The combined observation stream could reveal an additional case.** In the same seed the law `(6,((4,13),v0))==v0` was absent from the P12 endogenous proof store. It entered the P16 base and was recovered by the P24 full cold scan alone. The stream assay shows input sufficiency at P24. The native P16 base appearance does not establish that both strata were individually necessary.

Across the complete trajectories, the assessor replayed 523 certified construction incidences, including one genuine same-round dependency. It also replayed 117 ERE and 95 COH18 modifications. Their modified representations had 76 and 74 recorded later parent incidences. These are descriptive dependencies.

## Operational state, cost and scope

Full serialized checkpoints grew from roughly 0.34–0.40 MB at P4 to 1.42–1.84 MB at P24. Final endogenous states occupied about 0.66–1.07 MB, online theories 0.039–0.074 MB and the application caches 0.066–0.089 MB. The full checkpoint includes tools, exploration policy, accounting and the remaining representations. These sizes measure persisted bytes under the archive format. They do not measure the amount of independent mathematical information or provide a long-term growth bound.

Cumulative native checkpoint wall timers were 45.74 s for ERE and 43.84 s for COH18 across six runs per policy. These timers include instrumented operation. The recorded refresh-step CPU totals were 27.91 s and 25.52 s. CPU for the old, later and combined cold scans across both references was 8.25 s, 7.67 s and 13.55 s respectively. Those scans accounted for about 0.51 M, 0.55 M and 1.05 M verifier operations. Independent reproof and accounting were separate. Overall assessment consumed 48.89 s CPU. The archived cost fields distinguish observation capture, constructor monitoring and checkpoint measurement. Full native CPU and compression-only CPU were not separately measured. The timings do not rank the reference policies.

The study establishes that sequential autonomous revision can preserve bounded access to equations whose explicit forms it retires, and that later materialization depends on which operational evidence is available. The active pool already supplied proofs for all observed retirements. Those findings give insufficient justification for a new retention rule or Core version. The trajectories kept their original observation stores. Native deletion of supporting observations, its effect on future experience construction and the availability of knowledge after such deletion remain open.
