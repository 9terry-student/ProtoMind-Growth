"""The version 2 contract separates learned forecasts from theories."""
from wdg_multicore.contract import (NOT_IMPLEMENTED, ORIGIN_ADAPTER_EXTERNAL, ORIGIN_CORE,
    ORIGIN_EVALUATOR_ONLY, ORIGIN_EXTERNAL_AGENT, ORIGIN_HUMAN_PRIOR, canonical_digest)


def p18_provenance(adapter):
    previous = adapter.export_provenance_trace()
    questions = adapter.question_trace
    trace = [{"step": q["step"], "sha256": canonical_digest(q["rival_predictions"]),
              "source": ORIGIN_CORE if q["knowledge_revision_before"] > 0 else "UNVERIFIED"}
             for q in questions]
    return {"schema": "wdg_p18_provenance_v2",
            "hypothesis_origin": ORIGIN_EXTERNAL_AGENT,
            "hypothesis_scope": "experiment and externally specified rival architectures",
            "scientific_theory_origin": NOT_IMPLEMENTED,
            "rival_form_origin": ORIGIN_HUMAN_PRIOR,
            "learned_prediction_origin": ORIGIN_CORE if adapter.knowledge_revision else "UNVERIFIED",
            "question_origin": questions[-1]["selection_origin"] if questions else "UNVERIFIED",
            "question_scope": "selection from a supplied menu" if questions else "no native question invoked",
            "action_trace": previous["intervention_trace"],
            "competing_prediction_trace": trace,
            "external_agent_contributions": previous["external_agent_contributions"],
            "human_specified_priors": previous["human_specified_priors"],
            "evaluation_truth": ORIGIN_EVALUATOR_ONLY,
            "ADAPTER_FULL_STATE_RESTORE": ORIGIN_ADAPTER_EXTERNAL,
            "NATIVE_CHECKPOINT_RESTORE": NOT_IMPLEMENTED}
