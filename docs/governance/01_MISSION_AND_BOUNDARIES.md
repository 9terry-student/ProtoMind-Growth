# 01 — Mission, first principles and information boundaries

**Authority:** supplemental operational interpretation of `docs/RESEARCH_CONSTITUTION.md`, not a replacement.

## Objective

Develop a **nonlinguistic autonomous learner** which, from a cold start with empty scientific/concept memory and no pretrained human-science knowledge, can:

1. Observe, intervene and choose information-seeking actions.
2. Generate its own questions, conceptual variables, operations, competing hypotheses and predictions.
3. Design discriminating experiments, lock out-of-sample predictions before observing outcomes, falsify/revise explanations.
4. Preserve unaffected knowledge; reuse validated findings as cognitive tools to solve previously inaccessible problems.
5. Propose more general principles explaining multiple phenomena, while identifying genuinely unrelated cases and rejecting forced unification.
6. Progress in open-ended environments, and eventually contribute testable novel knowledge about reality.

A different native algebra, axiom system, symbol syntax or coordinate representation is **permitted**. It is not automatically novel: test isomorphism/operational equivalence, prediction, intervention and transfer. Researcher comprehension is not the acceptance criterion; empirical functionality and faithful causal tracing are.

## Four categories must never be conflated

| Category | Allowed? | Scientific claim |
|---|---|---|
| Core-generated from self-interaction and internal inference (`PROTOMIND_CORE_GENERATED`) | Yes | Candidate independent discovery, subject to test |
| Human-specified computation/inductive bias (`HUMAN_SPECIFIED_PRIOR`) | Yes if disclosed | Architectural prior, not a discovered theorem |
| External pretrained agent's idea (`EXTERNAL_RESEARCH_AGENT`) | Yes in tooling/design and external transfer experiments | **Not** Core independent discovery |
| Evaluator's hidden law, ground truth and future samples (`EVALUATOR_ONLY`) | Yes only on evaluator side | Must never enter the learning/prediction path |

Cold Start is **not** the absence of computation, sensors, loss functions or initial architecture. Enumerate all such priors, including data, prompts, teacher signals, rewards, initial weights, memory, training losses and evaluation APIs. Avoid human-solved examples/ground-truth concept IDs in the Core's learning stream. Track A/B and external studies may legitimately use priors **as baselines**.

## What is the "world discovery game"?

An open-ended *research objective*, not a trivial scalar reward. Instead of maximizing concept count or declaring 'solved all nature', measure held-out forecasts, causal discrimination, explanatory coverage **and limits**, reusable skills, ability to derive fresh questions, retained past competence, and cost. Never allow a self-generated test to certify its own validity.

## Why full unification remains a hypothesis

Some different phenomena may share an invariant structure; another pair may be irreducibly different or observationally indistinguishable under the available actions. Evaluate higher-level theory proposals against both shared-invariant and negative-control families. Reward accurate rejection, qualified applicability and bounded uncertainty as much as successful synthesis. Do not put 'everything must unify' into the Core's reward function.

## Keep NLP outside the knowledge-creation Core

Language interpretation/rendering is an optional, separately attributed adapter. The external Codex/Antigravity models may read human literature for *research management*, but their theories, labels and learned weights are not silently copied into the cold-start Core. For novel mathematical/physical assertions distinguish formal proofs under stated axioms from empirical verification of actual world laws.
