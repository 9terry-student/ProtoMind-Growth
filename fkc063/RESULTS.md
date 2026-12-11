# FKC-063: autonomous multigenerational growth in the unchanged native Core

**The preregistered existence hypothesis was supported at its threshold, in 2 of 6 held-out lineages.** In each positive lineage a previously obtained equation was an actual ordered parent of a first-observed native construction, followed by two more first-observed native constructions in separate reviews. Each intermediate was carried active and actually entered the later constructor. Each final equation stayed active from birth through P156, including at least one subsequent review. No laws, targets, probes, or rewards were introduced. The existing pure S/K native Core and inherited operating wrapper were unchanged.

| Lineage | First expansions | Active at birth | Distinct depth-3 ends | Persistent depth-3 ends | Maximum depth |
|---|---:|---:|---:|---:|---:|
| 54101 | 56 | 33 | 0 | 0 | 2 |
| 54113 | 1,635 | 236 | 1 | 1 | 3 |
| 54121 | 161 | 60 | 3 | 1 | 3 |
| 54133 | 31 | 9 | 0 | 0 | 1 |
| 54139 | 57 | 24 | 1 | 0 | 3 |
| 54151 | 8 | 3 | 0 | 0 | 2 |
| **Total** | **1,948** | **365** | **5** | **2** | **3** |

Counts are deduplicated within, not pooled across, independent lineages. Among first expansions, 1,666 had maximum eligible ancestry depth one, 217 depth two, 5 depth three, and 60 had no path from an eligible older root. All five deep ends were born early enough to observe a later review. The two active at birth stayed active; the other three were never observed active from birth through P156, rather than entering active use and then dropping out. This describes the recorded difference and does not establish its cause. Results were concentrated: 1,635 of 1,948 first expansions came from 54113, and four lineages had no persistent three-transition witness despite all being retained in the analysis.

## Actual mathematics

The persistent 54121 chain traces a recognizable input-recovering composition across three first-ever observed equations:

| First witnessed | Equation | Actual role |
|---|---|---|
| P40 | `((8,(12,v0)),v1)==v0` | Earlier native root, extracted by `iter_lift` |
| P136 | `((3,8),(12,v0))==v0` | First critical-pair child of the root and another actual law |
| P140 | `(8,(1,(12,v0)))==v0` | First child using the carried P136 proof |
| P144 | `(8,(2,(1,(12,v0))))==((4,11),v0)` | First child using the carried P140 proof; active P144, P148, P152, P156 |

Numbers are lineage-local learned tool labels, each pair is application, and `v0` and `v1` are open variables. The full ordered partner equations and constructor ordinals are recorded in `results/confirmatory_verification.json`. The second positive lineage, 54113, starts from the native revision `(6,0)==(5,23)` at P16, then first constructs `((1,(5,23)),v0)==(4,11)` at P144, `((23,1),v0)==(4,11)` at P148 and `((16,(23,1)),v0)==(4,11)` at P152. The final equation remained active through P156. All five depth-three endpoints used critical-pair construction in each of their three new links. The early root birth dates do not imply each root stayed active at every interim review.

## Verification and limits

The confirmatory registration commit was `cf195c011d8b6f24d801842c842c1bd2a3d6a817` and pinned 232 source hashes and six inherited input checkpoints before any confirmatory run. Six P132-to-P156 native continuations yielded 36 exact review checkpoints with traces. A separate replay and ancestry assessor checked native state, chronological proof ordinal, ordered direct parent, eligible input, locally normalized first-observed birth, open S/K equality and active retention. The assessor was run by the same investigator, not an independent person. Synthetic process controls, not passed to the native Core, separately verified that preexisting forms, uncarried parents and transient ends fail the primary criterion. Two disjoint pilot lineages reached P116: 6,183 first expansions, 248 verified depth-three ends, and 24 persistent ends (22 in 54001 and 2 in 54007). The pilot/confirmation difference is descriptive and confounds lineage and horizon.

This demonstrates unassisted and actively retained inter-review construction in some lineages. It does not demonstrate unbounded growth, unique causal necessity of the recorded premises, transfer to a different mathematical foundation, or discovery of a globally new theorem. Novelty means first occurrence in the observed inventory, actual eligible inputs and construction records, after exact interpreted tool-key and variable/symmetry normalization. Some apparently new equations may already have been logically derivable. Active persistence is observed at registered four-period reviews, not inside unlogged periods. The confirmation used 690.60 CPU-s for acquisition and 1,000.87 CPU-s inside successful independent native replay blocks; peak acquisition-worker RSS was 642,636 KiB. Six confirmatory raw archives account for 68,593,594 bytes, excluding the two pilot ZIPs and verification outputs.

## Research decision

Leave the Core unchanged. This study establishes that productive knowledge can propagate, but its witnesses do not establish that successive native construction realizes abstraction rather than specialization of known equations. FKC-064 will investigate whether a newly discovered general equation can bring previously distinct equations under one schema and be used as an actual parent of a fresh instance in later natural activity. This next assay remains external to the untouched native learner. No requirement is imposed on what it discovers.
