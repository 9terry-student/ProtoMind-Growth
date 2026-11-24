"""Causal probes around pinned adapters. World truth is outside this process."""
from contextlib import contextmanager
from copy import deepcopy
from itertools import product

import numpy as np
import torch
from wdg01a.common import check, digest
from wdg_c0.learner import LearnerRole
from wdg_multicore.contract import audit_core_ingress, CheckpointIntegrityError


class CausalLearner(LearnerRole):
    def pin_a(self, public):
        check(self.knowledge()["knowledge_revision"]>0,"empty training history")
        checkpoint=self.checkpoint()
        restored=self.probe_restore(public)
        check(restored["corrupt_rejected"] and not checkpoint["vault_marker_present"],"checkpoint boundary failure")
        check(restored.get("forecast")==self.forecast(public,False),"adapter restore forecast drift")
        self.initial_a=self.snapshot_p18() if self.track=="p18" else None
        return {"checkpoint":checkpoint,"restore_verified":True,"token":self.token}

    def snapshot_p18(self):
        m=self.adapter.learner
        return {"models":deepcopy([x.state_dict() for x in m.models]),
                "optimizers":deepcopy([x.state_dict() for x in m.optimizers]),
                "counters":m.cost(), "history":deepcopy(self.adapter.history),
                "revision":self.adapter.knowledge_revision,"revision_log":deepcopy(self.adapter.revision_log),
                "rng":torch.get_rng_state().clone(),
                "numpy_rng":deepcopy(self.adapter.rng.bit_generator.state)}

    def rewind_p18(self, fresh=False):
        pin=self.initial_a
        if not fresh:
            for model,state in zip(self.adapter.learner.models,pin["models"],strict=True):
                model.load_state_dict(state)
            for opt,state in zip(self.adapter.learner.optimizers,pin["optimizers"],strict=True):
                opt.load_state_dict(deepcopy(state))
        for key,value in pin["counters"].items():
            if hasattr(self.adapter.learner,key) and key not in ("parameters","parameter_bytes"):
                setattr(self.adapter.learner,key,value)
        self.adapter.history=deepcopy(pin["history"])
        self.adapter.knowledge_revision=pin["revision"]
        self.adapter.revision_log=deepcopy(pin["revision_log"])
        torch.set_rng_state(pin["rng"])
        self.adapter.rng.bit_generator.state=deepcopy(pin["numpy_rng"])
        check(self.knowledge()==self.cut,"rewind drift from sealed A")
        self.lineage=self.lineage[:self.cut["knowledge_revision"]+1]

    def direct(self, public):
        before=self.knowledge()
        if self.track=="p18":
            direct=self.adapter.learner.predict(np.asarray(public["observations"])).tolist()
            adapted=list(self.adapter.predict_before_observation({"observations":public["observations"]})["predictions"].values())
            # Learner order is shared/independent, while forecast values are local before JSON.
            check(direct==adapted,"P18 direct adapter mismatch")
        else:
            from track_b_origin.representation import initial
            task=public["tasks"][0]
            history=initial(np.asarray(task["start_obs"],dtype=np.float32))
            seq=np.asarray([[0]*task["horizon"],[1]*task["horizon"]],dtype=np.int64)
            direct=self.adapter.learner.rollout_sequences(history,seq,-1).tolist()
            adapted=self.adapter.predict_before_observation({"start_obs":task["start_obs"],"sequences":seq.tolist()})["predictions"]
            check(direct==adapted,"Track B direct adapter mismatch")
        check(self.knowledge()==before,"prediction changed learned state")
        return digest(direct)

    def update_p18(self, rows, mode):
        audit_core_ingress(rows)
        if mode not in {"native","reverse","reset_adam","balanced_replay","b_only","fresh"}:
            raise ValueError("unspecified update")
        if mode not in ("fresh",):
            self.rewind_p18()
        if mode=="reset_adam":
            for o in self.adapter.learner.optimizers:
                o.state.clear()
        if mode in ("balanced_replay","b_only"):
            a=self.adapter.history
            self.adapter.history=deepcopy(a[::8] if mode=="balanced_replay" else [])
        for row in rows[::-1] if mode=="reverse" else rows:
            self.observe(row)
        check(self.token==f"{id(self.adapter)}:{id(self.adapter.learner)}","learner identity changed")
        out={"state":self.knowledge(),"token":self.token,"lineage":self.lineage,
             "cost":self.adapter.learner.cost(),
             "retained_rows":len(self.adapter.history),"observed_b_hash":digest(rows)}
        if self.arm!="STRONG_GENERAL_LEARNER":
            out["provenance"]=self.report()["provenance"]
        return out

    @contextmanager
    def p18_component(self, component):
        model=self.adapter.learner.models[0]
        saved=deepcopy(model.state_dict())
        try:
            if component in ("encoder","head","both"):
                old=self.initial_a["models"][0]
                prefix="encoder." if component=="encoder" else "head."
                fitted={k:old[k] if component=="both" or k.startswith(prefix) else v for k,v in saved.items()}
                check(any(not torch.equal(fitted[k],saved[k]) for k in saved),"empty component edit")
                model.load_state_dict(fitted)
            yield
        finally:
            model.load_state_dict(saved)

    @contextmanager
    def track_component(self, component):
        m=self.adapter.learner
        lut,cross,gamma=m.node_lut.copy(),m.cross_matrix.copy(),m.gamma.copy()
        gates=dict(m.slot_gate)
        affected=[]
        if component.startswith("slot:"):
            ids=[int(component[5:])]
        elif component in ("relations","relations_cross"):
            ids=self.slots
        else:
            ids=[]
        for k in ids:
            if str(k) in m.net.blocks:
                tensor=m.net.blocks[str(k)]
                affected.append((tensor,tensor.detach().clone()))
        try:
            with torch.no_grad():
                for tensor,_ in affected:
                    tensor.zero_()
            if component in ("cross","relations_cross"):
                m.cross_matrix.fill(0)
            if component=="base_lut":
                m.node_lut.fill(0)
            if component=="base_decay":
                m.gamma.fill(0)
            if component=="slot_gates":
                m.slot_gate={}
            yield
        finally:
            with torch.no_grad():
                for tensor,value in affected:
                    tensor.copy_(value)
            m.node_lut,m.cross_matrix,m.gamma=lut,cross,gamma
            m.slot_gate=gates

    def measures(self, public, component="native"):
        audit_core_ingress(public)
        before=self.knowledge()
        result=None
        if self.track=="p18":
            with self.p18_component(component):
                out=self.forecast(public,False)
                flat=np.asarray(public["goal_contexts"]).reshape(-1,3).tolist()
                candidates=self.adapter.predict_before_observation({"observations":flat})["predictions"]
                result={**out,"menu_predictions":candidates}
        else:
            from track_b_origin.representation import initial
            from track_b_v101.planner import choose
            m=self.adapter.learner
            saved=m.plan_delta.copy()
            try:
                with self.track_component(component):
                    tasks=[]
                    for t in public["tasks"]:
                        h=initial(np.asarray(t["start_obs"],dtype=np.float32))
                        sequences=np.asarray(list(product(range(5),repeat=t["horizon"])),dtype=np.int64)
                        prediction=m.rollout_sequences(h,sequences,-1)
                        errors=np.abs(prediction[:,t["axis"]]-t["goal"])
                        rank=np.argsort(errors,kind="stable")
                        chosen=int(choose(m,h,t["horizon"],t["axis"],t["goal"]))
                        check(chosen==int(sequences[rank[0],0]),"native first action differs")
                        tasks.append({"plan":sequences[rank[0]].tolist(),"first":chosen,
                                      "top5":sequences[rank[:5]].tolist(),
                                      "predicted":prediction[rank[0]].tolist(),
                                      "rank_sha256":digest(rank.tolist())})
                    pred=self.forecast({"cases":public["cases"],"tasks":[]},False)["point"]
                    result={"plans":tasks,"point":pred}
            finally:
                m.plan_delta=saved
        check(self.knowledge()==before,"component probe mutated learned state")
        return {"prediction":result,"state":before}

    def provenance_attestation(self):
        return self.report()
