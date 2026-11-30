# NOUS-JEPA-ARCHITECTURE-PRERESEARCH-001

Independent next-generation architecture pre-research (parallel to R008; not R009; DEV/exploratory only).

- Start: `docs/NOUS_ARCH_PR001_00_EXECUTIVE_SUMMARY_KO.md`
- Mathematics: `docs/NOUS_ARCH_PR001_03_MATHEMATICAL_PRINCIPLES_KO.md`
- Architecture (NOUS-QPA): `docs/NOUS_ARCH_PR001_04_ARCHITECTURE_NOUS_QPA_KO.md`
- Validation code: `code/` (numpy only, single thread, below-normal priority; seeds 970001-970999)
- Results: `results/*.json`
- Reproduce: `cd code && python v12_algebra.py && python v2_reuse_forms.py && python v3_quotient.py && python v4_hankel_growth.py && python v5_revision.py`

No R008 file, process, registry, queue or seed was modified. No new gradient path. Not merged anywhere.

## Revision 1 (2026-12-01): synthesis with R008 final (f96dd4e)

Revision 1 keeps every first-pass file unchanged and adds R1 documents, checks V6-V10, and a new architecture decision (NOUS-CPS, which replaces NOUS-QPA as the R009 base).

- Start: `docs/NOUS_ARCH_PR001_R1_00_SUMMARY_KO.md`
- R008 evidence and ContraMamba sources: `docs/NOUS_ARCH_PR001_R1_01_R008_EVIDENCE_AND_SOURCES_KO.md`
- Mathematics (P2'', P4', P7-P12): `docs/NOUS_ARCH_PR001_R1_02_MATHEMATICAL_REVIEW_KO.md`
- Architecture (NOUS-CPS): `docs/NOUS_ARCH_PR001_R1_03_ARCHITECTURE_NOUS_CPS_KO.md`
- Validation V6-V10 (incl. V7b): `docs/NOUS_ARCH_PR001_R1_04_VALIDATION_V6_V10_KO.md`
- R009 plan (proposal, not started): `docs/NOUS_ARCH_PR001_R1_05_R009_DEVELOPMENT_PLAN_KO.md`
- Handoff: `docs/NOUS_ARCH_PR001_R1_06_HANDOFF_KO.md`
- Seeds: 971101-971550 (range 971001-971999, `results/SEED_COLLISION_CHECK_REV1.json`)
- Reproduce: `cd code && python v6_grounding_quotient.py && python v7_temporal_formation.py && python v7b_swap_search.py && python v8_inquiry_objective.py && python v9_knowledge_basis.py && python v9b_dirsel5.py && python v10_comp8_formation.py && python v10b_nok_depth5.py comp8 && python v10b_nok_depth5.py comp8h && python v10c_sample_curve.py comp8 && python v10c_sample_curve.py comp8h`

R008 code and results were neither modified nor executed (V10 re-implements the CompWorld8 dynamics independently from the source text).
