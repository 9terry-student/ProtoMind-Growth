"""Independent per-goal qualification budgets and full candidate accounting."""
from dataclasses import dataclass
from enum import StrEnum


class Goal(StrEnum):
    RELATION_REQUIRED = "RELATION_REQUIRED"
    BASE_SUFFICIENT = "BASE_SUFFICIENT"
    NULL = "NULL"
    WRONG_RELATION = "WRONG_RELATION"
    FALSE_CONTEXT = "FALSE_CONTEXT"


@dataclass(frozen=True)
class Trial:
    matches: dict
    metrics: dict


def qualify(root, budgets, evaluate):
    if set(budgets) != set(Goal) or any(type(n) is not int or n < 1 for n in budgets.values()):
        raise ValueError("one positive integer budget for every goal")
    pending = set(Goal)
    counts = dict.fromkeys(Goal, 0)
    decisions, trace = {}, []
    for index in range(max(budgets.values())):
        active = frozenset(pending)
        if not active:
            break
        for kind in active:
            counts[kind] += 1
        try:
            trial = evaluate(index, active)
            if not set(trial.matches) <= active:
                raise ValueError("evaluator returned a result for an inactive type")
        except Exception as exc:
            error = {"attempt": index + 1, "type": type(exc).__name__, "message": str(exc)}
            trace.append({"attempt": index + 1, "active": sorted(active), "error": error})
            for kind in active:
                decisions[kind] = {"status": "EVALUATOR_ERROR", "attempts": counts[kind]}
            return {"root": root, "status": "EVALUATOR_ERROR",
                    "goals": decisions, "trace": trace, "error": error}
        trace.append({"attempt": index + 1, "active": sorted(active),
                      "admitted": sorted(trial.matches), "physics": trial.metrics})
        for kind in sorted(active):
            if kind in trial.matches:
                decisions[kind] = {"status": "QUALIFIED", "attempts": counts[kind],
                                   "task": trial.matches[kind]}
                pending.remove(kind)
            elif counts[kind] == budgets[kind]:
                decisions[kind] = {"status": "BUDGET_EXHAUSTED", "attempts": counts[kind]}
                pending.remove(kind)
    return {"root": root, "status": "COMPLETED", "goals": decisions, "trace": trace}


def adjudicate(roots, minimum=2):
    if len({row["root"] for row in roots}) != len(roots):
        raise ValueError("duplicate candidate roots")
    eligible = [r["root"] for r in roots if r["status"] == "COMPLETED"
                and r["goals"][Goal.RELATION_REQUIRED]["status"] == "QUALIFIED"]
    errors = [r["root"] for r in roots if r["status"] == "EVALUATOR_ERROR"]
    return {"candidate_count": len(roots), "eligible_count": len(eligible), "eligible": eligible,
            "evaluator_errors": errors,
            "status": ("RELATION_REQUIRED_WORLD_POOL_VERIFIED"
                       if len(eligible) >= minimum and not errors else "HOLD"),
            "hold_reason": ("EVALUATOR_ERROR" if errors else
                            "INSUFFICIENT_RELATION_REQUIRED_ROOTS" if len(eligible) < minimum else None),
            "conditional_core_success": "NOT_EXECUTED", "unconditional_core_success": "NOT_EXECUTED"}
