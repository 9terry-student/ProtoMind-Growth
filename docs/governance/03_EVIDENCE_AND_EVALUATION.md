# 03 — Scientific evidence, generated worlds and falsifiable predictions

## Mandatory capabilities in the research program

**A. Novel experiment/world/evaluation generation.** A generator must create executable and independently auditable scenarios with structural variation, not merely parameter or seed shuffling. Track the exact physical simulator and evaluation oracle separately from any agent. Some worlds must have shared abstractions and some must not. Validate reachability, observability, stochasticity, difficulty and policy-independent selection where appropriate.

**B. New-theory prospective prediction and falsification.** Before an outcome is revealed, commit (timestamp/hash) the candidate theory, alternative theories, prior observations, novel intervention, expected discriminating result, applicability scope, statistical decision procedure, evaluation budget, and falsifier. Then execute an independently seeded evaluation. Failed forecasts must survive unchanged.

These are **program-level nonnegotiables**; not every engineering unit test must instantiate the entire discovery loop.

## Distinct systems and trust boundary

1. **External World Generator** may be designed/programmed by pretrained LLMs or researchers. It can generate simulated physics but must disclose its prior. Source is not part of Core's memory or prompt.
2. **Cold-Start ProtoMind Core** receives only permitted observation/action feedback and disclosed minimal computational priors. Core-generated experiment proposals must arise from traceable Core state, not from a Director prompt.
3. **Independent Evaluator** owns world secrets, holdout distributions, intervention results and scientific gate. An agent that generates a test cannot rewrite or mark it passed after seeing results.
4. **External Director/Critic** can audit and compare with human literature. Such comparison is external post-discovery analysis, **never injected scientific knowledge** into a Cold-Start evaluation.

## Core autonomy evidence ladder

- A0: external model proposes and tests a synthetic method; *external algorithm research* only.
- A1: Core learns from own actions but solves an externally specified goal; *experience learning*.
- A2: Core independently proposes its question/competing hypotheses; elimination of a Core-generated question changes subsequent learning.
- A3: Core designs and executes discriminating experiments and locks novel predictions before observing data.
- A4: Core reconstructs/extends conceptual system, including cross-world transfer and explicit no-unification cases.
- A5: repeated open-ended cycles expand externally tested reachable explanations and questions without losing unaffected competence.

One level does not imply later levels. An external AI-Edison paper idea is not A2 merely because a Core later executes it.

## Primary comparisons and controls

Use equal interaction, action, memory and realistically comparable computation budgets: random inquiry; fixed curriculum; strong non-cell neural dynamics learner; strong fixed human-grammar model; Core-generated-question ablation and replacement; predicted-theory drop/shuffle; matched non-integrating multi-model baseline; oracle **only on evaluator side**. Compare both nominal world and out-of-distribution (OOD) structures, changed coordinate representations, null/no-common-principle worlds, confounded observation, state-dependent actions, partial observability and stationary noise.

## What success must show

- **Independent future prediction**, *not* fit to data already seen.
- **Causal difference** where claimed: an actual environment intervention and an alternative explanation removed; internal ablation is a different claim.
- **New expressive usefulness**, not renamed coordinate axes or equivalent symbols. Check whether a mapping/isomorphism transforms the new representation into the old one; if equivalent, report independent discovery or compression, not a new mathematical law.
- **Knowledge reuse**: same model instance/validated learned knowledge helps a genuinely new question, not copied oracle answers.
- **Negative-control calibration**: rejects unjustified theory mergers and false relations with measured abstention and false discovery costs.
- **Costs and harms**: CPU/GPU actual usage, interventions, real plan success, abstention, regression, model complexity and memory footprint.

## Preregistration and honest epistemic status

Use `IDEA`, `DESIGNED`, `DEV_TESTED`, `FROZEN`, `INDEPENDENT_CONFIRMED`, `FALSIFIED`, `INCONCLUSIVE`, `SCIENTIFIC_HOLD`. Only mark supported according to that contract; keep prior status and never silently reuse development examples for independent confirmation. Precommit environment seeds/hashes and repeatable generator manifest. Do not call correlated goals 'independent worlds'. Do not infer general universality from synthetic generators. Distinguish new synthetic discovery, independent rediscovery and genuinely human-unknown scientific claim; the latter needs prior-art review and external replication.

## Suggested minimal machine-readable evidence schema (proposal)

```json
{
  "schema": "pm_world_discovery_evidence_v1",
  "core_initialization": "COLD_START",
  "concept_source": "PROTOMIND_CORE_GENERATED",
  "experiment_origin": "PROTOMIND_CORE_GENERATED",
  "world_origin": "EXTERNAL_RESEARCH_AGENT",
  "world_generator_sha256": "<hash>",
  "core_code_sha256": "<hash>",
  "pre_prediction_commit_sha256": "<hash>",
  "unseen_environment_manifest_sha256": "<hash>",
  "falsifier": "<precommitted refutable statement>",
  "evaluation_status": "DEV_TESTED",
  "counterevidence": [],
  "independent_world_count": 0,
  "resource_receipts": []
}
```

The strings above are **illustrative fields**, not claims about an existing implementation. Preserve the exact current charter's four provenance names; no silent conversion of external output to Core output.
