"""Bounded native reconsideration with optional witnessed relation priority."""
import json

from fkc046.run import blob, elapsed
from fkc047.observe import digest, serial
from fkc049.intervention import combine, first_pools, state_pools
from .relations import Relations, affected, changed, demand, inventory
from protomind_core.core import eq_key_str


def eq_context(pools, kw):
    return digest(serial([pools,{k:v for k,v in kw.items()
                        if k not in {"examined_keys","phase2_max_cands","dormant_sr","dormant_bal"}}]))


def justified(review):
    return {eq_key_str(r["orig_lhs"], r["orig_rhs"]) for r in review["decision_log"] if r["action"] in
            {"MAINTAIN_ENTAILED_SHORTCUT","MAINTAIN_EXECUTABLE_EXPERIENCE"}}


class Review:
    def __init__(self, revision, arm, budget, sink):
        self.revision, self.arm, self.budget, self.sink = revision, arm, budget, sink
        self.store = Relations() if arm == "proactive" else None

    def initialize(self, state):
        if self.store is not None:
            self.store.update(inventory(state))

    def __call__(self, red, bal, **kwargs):
        initial = first_pools(red,bal,kwargs)
        acq_cpu = []
        prev = inventory(initial)
        prior = self.store.export() if self.store else {}
        if self.store:
            old_rel, acquisition = elapsed(lambda: self.store.update(prev))
            acq_cpu.append(acquisition)
        else:
            old_rel = {}
        (state, native_bytes, ledger), ntime = elapsed(lambda:self.revision(red,bal,**kwargs))
        first = json.loads(native_bytes)
        first_out = state_pools(state)
        remaining = self.budget
        seen = set()
        events = []
        stable = False
        favor = self.arm != "whole"
        while True:
            pools = state_pools(state)
            cur = inventory(pools)
            fires = changed(prev,cur) if favor else set()
            relation_time = []
            new_rel, focus, walk = {}, set(), None
            if self.store:
                new_rel, acq = elapsed(lambda:self.store.update(cur))
                acq_cpu.append(acq)
            if favor and fires:
                if self.store is None:
                    old_rel, cost = elapsed(lambda:demand(prev))
                    relation_time.append(cost)
                    new_rel, cost = elapsed(lambda:demand(cur))
                    relation_time.append(cost)
                focus, walk = elapsed(lambda: affected(old_rel,new_rel,fires,cur))
            active = {k for k,(i,_) in cur.items() if i < 2}
            chosen = focus & active
            # If the relation set is empty or covers all active laws, run a complete pass.
            focused = bool(chosen and chosen != active)
            scope = active-chosen if focused else set()
            fingerprint = eq_context(pools,kwargs)
            stamp = (fingerprint,tuple(sorted(scope)))
            slots = max(1,sum(map(len,pools)))
            if stamp in seen or slots > remaining:
                stop = "DEFERRED_REPEAT" if stamp in seen else "DEFERRED_BUDGET"
                break
            seen.add(stamp)
            remaining -= slots
            args = {**kwargs,"dormant_sr":pools[2],"dormant_bal":pools[3],
                    "examined_keys":scope,"phase2_max_cands":None}
            (state, data, extra), timing = elapsed(lambda:self.revision(*pools[:2],**args))
            result = json.loads(data)
            output = state_pools(state)
            out_digest = eq_context(output,kwargs)
            events.append({"input":pools,"output":output,"audit":result,"slots":slots,"focus":sorted(focus),
                           "mode":"FOCUSED" if focused else "FULL","fired":sorted(fires),"scope":sorted(scope),
                           "in":fingerprint,"out":out_digest,"relation_input":[old_rel,new_rel] if favor and fires else [],
                           "relation_construction":relation_time,"traversal":walk,"review_time":timing})
            combine(ledger,extra)
            if not focused and fingerprint == out_digest and result["summary_counts"]["phase2_deferred_budget"] == 0:
                stable, stop = True, "STABLE_BOUNDED_PASS"
                break
            prev, old_rel = cur, new_rel
        if self.store:
            relation_out, time = elapsed(lambda:self.store.update(inventory(state_pools(state))))
            acq_cpu.append(time)
            # Include the full duplicated relation evidence in the operational-state accounting.
            retained_bytes = len(blob(self.store.rows))
        else:
            relation_out, retained_bytes = {}, 0
        original_examined = state["examined_keys"]
        state["examined_keys"] = sorted(justified(events[-1]["audit"])
                                        & set(original_examined)) if stable else []
        self.sink({"first":first,"first_input":initial,"first_output":first_out,"native_time":ntime,
                   "context":serial(kwargs),"proactive_prior":prior,"acquisition":acq_cpu,"passes":events,
                   "stop":stop,"visit_used":self.budget-remaining,"end_relations":relation_out,
                   "operational_relation_bytes":retained_bytes,"examined_out":state["examined_keys"]})
        return state,native_bytes,ledger
