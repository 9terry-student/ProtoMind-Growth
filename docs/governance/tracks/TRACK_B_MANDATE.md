# Track mandate — Track B cold-start active world learning

**Separate scientific track; no forced source merge.** Track B tests whether a learner can acquire an internally useful world model and exploration skills from its own observations/actions without pretrained scientific knowledge, predefined true law names or teacher-provided answers.

## Historical baseline

The v0.10.9 confirmation includes real conditional compositional successes **and** cases where strong baselines outperform B2. v0.10.10 demonstrated on a small development Null set that spurious relation memory may cause actual plan failure, corrected by selective removal. It is **not** an independent confirmation. Recheck `research/ag-blind-compositional-v1010` and its frozen evidence before proceeding.

## Required near-term task

Audit Hinge/family generator assumptions, supervised labels, action/observation interface, prewired relation slots, true matrix leakage, prior networks and self-directed experiments. Preserve stronger baselines. Create a cold-start exploration experiment where Core chooses probe actions because they discriminate its competing hypotheses rather than because the experimenter handed it the correct subquestion.

## Mandatory prospective research cases

1. Nonlinguistic Core-driven exploration vs random/fixed/fair strong planning controls.
2. Model-generated experiments with verified information and future predictive benefit.
3. Novel world structures and sensor/coordinate transformations, not just shuffled seeds.
4. Alternative native representation approaches with zero concept labels.
5. Longitudinal memory/knowledge reuse; distinguish capacity growth from new accessible abilities.
6. Jointly learn useful relations but identify false relation *use* and damage in planning.
7. Shared-invariant and no-shared-invariant world families; penalize false cross-domain unification.
8. Intrinsic curiosity vs random noise to avoid unlearnable novelty traps.

## Outputs

`initialization_and_prior_audit`, `question_and_action_trace`, `world_family_manifest`, `prelocked_prediction`, `null_harm_trace`, `reused_knowledge`, `transfer_and_failure`, `resource_cost`, `scientific_status`. Do not inflate same-world goals into independent sample counts. Preserve old baselines and development/confirmation separation.
