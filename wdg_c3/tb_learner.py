"""Pin the native learner and use c1 component interventions on a fixed panel."""
from itertools import product

import numpy as np
from wdg01a.common import check
from wdg_multicore.contract import audit_core_ingress
from wdg_c1.learner import CausalLearner


class PanelLearner(CausalLearner):
    def measures(self, public, component="native"):
        from track_b_origin.representation import initial
        from track_b_v101.planner import choose
        audit_core_ingress(public)
        before = self.knowledge()
        model = self.adapter.learner
        strong = self.arm == "STRONG_GENERAL_LEARNER"
        saved = None if strong else model.plan_delta.copy()
        try:
            with self.track_component(component) if not strong else self.mask(False):
                plans = []
                for task in public["tasks"]:
                    h = initial(np.asarray(task["start_obs"], dtype=np.float32))
                    seq = np.asarray(list(product(range(5), repeat=task["horizon"])), dtype=np.int64)
                    pred = (np.asarray(self.neural_rollout(task["start_obs"], seq.tolist()))
                            if strong else model.rollout_sequences(h, seq, -1))
                    rank = np.argsort(np.abs(pred[:,task["axis"]]-task["goal"]), kind="stable")
                    first = int(seq[rank[0],0])
                    if not strong:
                        check(first == int(choose(model,h,task["horizon"],task["axis"],task["goal"])),
                              "native planner diverged")
                    plans.append({"plan": seq[rank[0]].tolist(), "first": first,
                                  "top5": seq[rank[:5]].tolist(), "rank": rank.tolist(),
                                  "predicted": pred[rank[0]].tolist()})
                point = self.forecast({"cases": public["cases"], "tasks": []}, False)["point"]
        finally:
            if not strong:
                model.plan_delta = saved
        check(before == self.knowledge(), "component probe mutated learned state")
        return {"state": before, "prediction": {"plans": plans, "point": point}}
