"""Changes in extraction visibility and complete bounded reconsideration."""
from collections import Counter
from itertools import islice
import json

from fkc046.run import elapsed
from fkc047.observe import digest, serial
from protomind_core.core import PersistentEndoState

GROUPS = ("active_reducing", "active_balanced", "dormant_reducing", "dormant_balanced")


class View:
    """Project application records for extraction without changing the execution store."""
    def __init__(self, core, cache):
        object.__setattr__(self, "core", core)
        object.__setattr__(self, "app_cache", cache)

    def __getattr__(self, key):
        return getattr(self.core, key)

    def __setattr__(self, key, value):
        setattr(self.core, key, value)


def reset_extractor(core, cut, scientific_sink):
    params = core._online_endo_state.to_dict()["params"]
    clean = PersistentEndoState(**params)
    core._online_endo_state = clean
    update = clean.update

    def restricted(core, **kw):
        selected, cost = elapsed(lambda: dict(islice(core.app_cache.items(), cut, None)))
        visible = sorted((f, a, e) for (f, a), e in selected.items() if e is not None)
        result = update(View(core, selected), **kw)
        scientific_sink(core.completed_periods + 1, {
            "cut": cut, "visible_count": len(visible), "visible_sha256": digest(visible),
            "ingested": result["new_edges_ingested"], "ledger": result["cost_ledger"],
            "full_rows": len(core.app_cache), "projection": cost,
        })
        return result

    clean.update = restricted


def digest_context(pools, kwargs):
    scope = {k: v for k, v in kwargs.items() if k not in {"examined_keys", "phase2_max_cands", "dormant_sr", "dormant_bal"}}
    return digest(serial((pools, scope)))


def first_pools(sr, bal, kwargs):
    return (sr, bal, kwargs["dormant_sr"], kwargs["dormant_bal"])


def state_pools(state):
    return tuple(state[k] for k in GROUPS)


def combine(ledger, other):
    for k in ("summary_counts", "action_counts", "revision_5key"):
        ledger[k] = dict(Counter(ledger[k]) + Counter(other[k]))
        # Core expects zero-valued status and summary slots to remain present.
        for slot in other[k]:
            ledger[k].setdefault(slot, 0)
    for k in ("verifier_calls_total", "verifier_db_steps_total", "verifier_db_ops_total",
              "deleted_count", "total_wall_sec"):
        ledger[k] += other[k]
    ledger["reactivated_keys"] = sorted(set(ledger["reactivated_keys"]) | set(other["reactivated_keys"]))


class Reconsider:
    def __init__(self, revise, slots, sink):
        self.revise = revise
        self.slots = slots
        self.certificate = None
        self.sink = sink

    def __call__(self, sr, bal, **kwargs):
        (state, audit, ledger), first_time = elapsed(lambda: self.revise(sr, bal, **kwargs))
        first = json.loads(audit)
        passes, spent, encountered = [], 0, set()
        scope_args = {**kwargs, "examined_keys": set(), "phase2_max_cands": None}
        # Retain exactly the inputs to the native decision function that can affect this comparison.
        evidence = serial(scope_args)
        incoming_cert = self.certificate
        while True:
            pools = state_pools(state)
            context = digest_context(pools, scope_args)
            if context == self.certificate:
                stop = "REUSED" if not passes else "STABLE"
                break
            if context in encountered:
                self.certificate = None
                stop = "REPEATED_CONTEXT"
                break
            cost = max(1, sum(map(len, pools)))
            if spent + cost > self.slots:
                self.certificate = None
                stop = "DEFERRED_BUDGET"
                break
            encountered.add(context)
            spent += cost
            args = {**scope_args, "dormant_sr": pools[2], "dormant_bal": pools[3]}
            (state, raw, extra), timing = elapsed(lambda: self.revise(pools[0], pools[1], **args))
            review = json.loads(raw)
            output_context = digest_context(state_pools(state), scope_args)
            if review["summary_counts"]["phase2_deferred_budget"] == 0 and context == output_context:
                self.certificate = context
            passes.append({"input": pools, "output": state_pools(state), "context": context,
                           "output_context": output_context, "audit": review, "slots": cost,
                           "timing": timing})
            combine(ledger, extra)
        self.sink({"first_input": first_pools(sr, bal, kwargs), "first_output": first,
                   "first_pool_output": passes[0]["input"] if passes else state_pools(state),
                   "context_evidence": evidence, "incoming_certificate": incoming_cert,
                   "outgoing_certificate": self.certificate, "stop_context": context,
                   "stop": stop, "spent": spent, "passes": passes, "first_time": first_time})
        return state, audit, ledger
