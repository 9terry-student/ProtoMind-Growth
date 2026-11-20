"""Fresh fixture-independent coordinator. Admission has no authority in this build."""
from analysis import family_summary, fresh_bootstrap_plan
from generator import evaluation_roster, fresh_world
from release_gate import require_fresh_admission
from runner import evaluate, invalid_world


def run_fresh(root, manifest):
    require_fresh_admission()
    families = {}
    for family, count in evaluation_roster().items():
        attempts = []
        names = ("primary", "complement") if family == "D" else ("primary",)
        for index in range(count):
            try:
                packet, schedules = fresh_world(family, index)
                attempt = evaluate(root, manifest, packet, schedules, label="fresh-evaluation")
            except (ArithmeticError, ValueError, TypeError, OSError) as exc:
                attempt = invalid_world(names, f"WORLD_GENERATION:{type(exc).__name__}")
            attempts.append(attempt)
        families[family] = {"worlds": attempts,
                            "summary": family_summary(family, attempts, fresh_bootstrap_plan(family))}
    return {"scope": "EXPLORATORY_DEVELOPMENT_ONLY", "families": families}
