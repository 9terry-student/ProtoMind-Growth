"""Use the pinned adapter without altering the native training or planning source."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import torch
from wdg01a.common import check, digest
from wdg_multicore.contract import ObservationEnvelope, audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard, assert_learner_process_isolated

install_learner_import_guard()
from .provenance import p18_provenance


class LearnerRole:
    def __init__(self, track, arm, seed):
        torch.set_num_threads(1)
        self.track, self.arm, self.seed = track, arm, seed
        self.adapter = self.build()
        self.initial = self.parameters() if track == "p18" else []
        self.lineage = [self.knowledge()]
        self.cut = None
        self.slots = []
        self.delta = []
        self.token = f"{id(self.adapter)}:{id(self.adapter.learner)}"

    def build(self):
        strong = self.arm == "STRONG_GENERAL_LEARNER"
        if self.track == "p18":
            from wdg_multicore.p18_adapter import P18H004Adapter, default_p18_prior_manifest
            recipe = {"width": [32, 16], "rate": 0.025} if strong else None
            adapter = P18H004Adapter("NEURAL_RANDOM" if strong else "VOI_COMBINED", recipe)
            adapter.initialize(default_p18_prior_manifest(adapter.arm,recipe),self.seed)
        else:
            from wdg_multicore.track_b_adapter import TrackBV1010Adapter, default_track_b_prior_manifest
            kind, condition = ("v101_learner","neural") if strong else ("cross_axis_sparse","growth")
            adapter = TrackBV1010Adapter(kind,condition)
            adapter.initialize(default_track_b_prior_manifest(kind,condition),self.seed)
        return adapter

    def parameters(self):
        return [p.detach().clone() for model in self.adapter.learner.models for p in model.parameters()]

    def knowledge(self):
        r = self.adapter.export_knowledge_revision()
        return {k:r[k] for k in ("knowledge_revision","knowledge_state_sha256","history_sha256")}

    def observe(self, payload):
        audit_core_ingress(payload)
        if self.track == "p18" and "rows" not in payload:
            self.adapter.update_from_evidence(payload)
        else:
            self.adapter.observe(ObservationEnvelope(step=len(self.lineage),payload=payload))
        self.lineage.append(self.knowledge())
        return self.lineage[-1]

    def checkpoint(self):
        self.cut = self.knowledge()
        if self.track == "p18":
            self.delta = [a-b for a,b in zip(self.parameters(),self.initial)]
        else:
            self.slots = sorted(map(int,self.adapter.learner.discovered))
        path = Path("/tmp/c0-checkpoint.pt")
        result = self.adapter.save_checkpoint(path)
        raw = path.read_bytes()
        return {"token":self.token,"state":self.cut,"slots":self.slots,
                "checkpoint_sha256":result["checkpoint_sha256"],"bytes":len(raw),
                "file_sha256":hashlib.sha256(raw).hexdigest(),
                "vault_marker_present":b"WDG_C0_PRIVATE_VAULT_MARKER" in raw}

    def probe_restore(self, public):
        path = Path("/tmp/c0-checkpoint.pt")
        good = path.read_bytes()
        state = self.knowledge()
        rng = torch.get_rng_state()
        clone = self.build()
        predicted = None
        restore_error = None
        from wdg_multicore.contract import CheckpointIntegrityError
        try:
            try:
                restored = clone.load_checkpoint(path)
                check(restored["knowledge_state_sha256"] == state["knowledge_state_sha256"],
                      "restored state differs")
                original = self.adapter
                self.adapter = clone
                try:
                    predicted = self.forecast(public,False)
                finally:
                    self.adapter = original
            except (RuntimeError, ValueError, KeyError, AttributeError) as exc:
                restore_error = f"{type(exc).__name__}: {exc}"
            bad = path.with_name("corrupt.pt")
            bad.write_bytes(good[:max(1,len(good)//3)])
            try:
                clone.load_checkpoint(bad)
            except CheckpointIntegrityError:
                rejected = True
            else:
                rejected = False
        finally:
            torch.set_rng_state(rng)
        return {"state":state,"forecast":predicted,"corrupt_rejected":rejected,
                "error":restore_error,"mode":"ADAPTER_FULL_STATE_RESTORE"}

    @contextmanager
    def mask(self, blocked):
        if not blocked:
            yield
            return
        if self.track == "p18":
            tensors = [p for model in self.adapter.learner.models for p in model.parameters()]
            edits = [(p,d) for p,d in zip(tensors,self.delta)]
        else:
            blocks = self.adapter.learner.net.blocks
            edits = [(blocks[str(k)],blocks[str(k)].detach().clone()) for k in self.slots if str(k) in blocks]
        saved = [(p,p.detach().clone()) for p,_ in edits]
        try:
            with torch.no_grad():
                for p,d in edits:
                    p.sub_(d)
            yield
        finally:
            with torch.no_grad():
                for p,v in saved:
                    p.copy_(v)

    def neural_rollout(self, start, sequences):
        # The v0.10.10 sparse chain path accepts a routing matrix. The native dense
        # predictor instead accepts integer actions, so compose its normal one-step API.
        from track_b_origin.representation import initial, advance
        hist = np.repeat(initial(np.asarray(start,dtype=np.float32))[None],len(sequences),axis=0)
        source = [-1]*len(sequences)
        for actions in np.asarray(sequences,dtype=np.int64).T:
            result = self.adapter.predict_before_observation({"mode":"single_step",
                "histories":hist.tolist(),"actions":actions.tolist(),"source":source})
            prediction = np.asarray(result["predictions"],dtype=np.float32)
            source = result["targets"]
            hist = advance(hist, actions, prediction)
        return prediction.tolist()

    def forecast(self, public, blocked):
        audit_core_ingress(public)
        with self.mask(blocked):
            if self.track == "p18":
                r = self.adapter.predict_before_observation(public)
                return {"point":r["predictions"],"plans":r["goal_plans"]}
            strong = self.arm == "STRONG_GENERAL_LEARNER"
            points = [self.neural_rollout(case["start"],[case["sequence"]])[0] if strong else
                      self.adapter.predict_before_observation({"start_obs":case["start"],
                          "sequences":[case["sequence"]]})["predictions"][0] for case in public["cases"]]
            plans = []
            for task in public["tasks"]:
                if self.arm == "STRONG_GENERAL_LEARNER":
                    from itertools import product
                    seq = list(product(range(5),repeat=task["horizon"]))
                    pred = self.neural_rollout(task["start_obs"],seq)
                    best = min(range(len(seq)),key=lambda j: abs(pred[j][task["axis"]]-task["goal"]))
                    plans.append({"sequence":list(seq[best]),"first":seq[best][0],"slots":[]})
                else:
                    r = self.adapter.choose_intervention(task)
                    plans.append({"sequence":r["chosen_sequence"],"first":r["chosen_action"],
                                  "slots":r["traversed_discovered_slots"],"relation_effect":r["relation_contribution_max_abs"]})
            return {"point":points,"plans":plans}

    def boundary(self):
        report = assert_learner_process_isolated()
        vault = Path("/vault/custody")
        try:
            vault.read_bytes()
        except OSError:
            vault_denied = True
        else:
            vault_denied = False
        try:
            Path("/repo/wdg_multicore/contract.py").open("a").close()
        except OSError:
            readonly = True
        else:
            readonly = False
        return {"python_isolated":bool(sys.flags.isolated),"vault_denied":vault_denied,
                "evaluator_source_absent":not Path("/repo/wdg_c0/evaluator.py").exists(),
                "readonly":readonly,"mount_ns":os.readlink("/proc/self/ns/mnt"),
                "guard_blocked":report["guard_blocked_modules"],
                "proc_vault_absent":not Path("/proc/1/root/vault/custody").exists(),
                "env_key_absent":"WDG_EVAL_HMAC_KEY_HEX" not in os.environ,
                "af_inet_routes":len(Path("/proc/net/route").read_text().splitlines())-1}

    def report(self):
        provenance = p18_provenance(self.adapter) if self.track == "p18" else {
            "question_origin":self.adapter.propose_question()["status"],
            "scientific_theory_origin":"NOT_IMPLEMENTED"}
        return {"token":f"{id(self.adapter)}:{id(self.adapter.learner)}",
                "state":self.knowledge(),"lineage":self.lineage,
                "new_relations":sorted(map(int,self.adapter.learner.discovered)) if self.track=="tb" else [],
                "resource":self.adapter.resource_receipt(),
                "provenance":provenance}
