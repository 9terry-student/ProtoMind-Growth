"""Provider contract fault injection and comparison on M1c's saved decisions."""
from dataclasses import asdict, replace
import gzip
import json
from threading import Event, Thread

import numpy as np

from p18_m1b.interface_runs import permute_interface
from p18_m1b.world import ConceptActionWorld

from .atomic import AtomicProvider, ContractError, RevisionPin


class DirectionWorld:
    ACTIONS=2

    def __init__(self, *, inversion=False, sensor_swapped=False):
        self.state=[0.0,0.0]
        self.inversion=inversion
        self.sensor_swapped=sensor_swapped

    def step(self, action):
        direction=(1 if action==0 else -1)*(-1 if self.inversion else 1)
        self.state[0 if self.sensor_swapped else 1]+=0.40*direction
        return self.state.copy()


PIN=RevisionPin("c0","rule0",1)
SECOND=RevisionPin("dep","dep_rule",1)


def lease_for(p, proof, sequence=(0,), *, ttl=2):
    view=p.observe()
    return p.issue(view,proof_context=proof,pins=(PIN,SECOND),sequence=sequence,
                   goal=(1,1,0.25),bounds={"lo":view.values,"hi":view.values},
                   proof_id="mechanism-fixture",ttl=ttl)


def mechanisms():
    cases=("STABLE","MAPPING_CHANGED_BEFORE_VERIFICATION","MAPPING_CHANGED_DURING_VERIFICATION",
           "MAPPING_CHANGED_AFTER_VERIFICATION","MAPPING_CHANGED_MID_ROUTE","SENSOR_IDS_ONLY",
           "ACTION_IDS_ONLY","STALE_EPOCH_REPLAY","ABA","RESTORED_STALE_LEASE","CONCEPT_REVISION_CHANGED",
           "NON_ATOMIC_PROVIDER","ONE_USE_REPLAY","EXPIRED")
    rows=[]
    for label in cases:
        p=AtomicProvider(DirectionWorld(),available=label!="NON_ATOMIC_PROVIDER")
        p.replace_live_revisions((PIN,SECOND))
        leases=[]
        rejection=None
        outcomes=[]
        try:
            original=p.observe()
            if label=="MAPPING_CHANGED_BEFORE_VERIFICATION":
                p.replace_interface(DirectionWorld(inversion=True))
            stamp,_=p.verification_surface()
            if label=="MAPPING_CHANGED_DURING_VERIFICATION":
                p.replace_interface(DirectionWorld(inversion=True))
            p.finalize_verification(original if label=="MAPPING_CHANGED_BEFORE_VERIFICATION" else stamp)
            lease=lease_for(p,stamp,sequence=(0,1) if label=="MAPPING_CHANGED_MID_ROUTE" else (0,),
                            ttl=1 if label=="EXPIRED" else 2)
            leases.append(asdict(lease))
            if label in ("MAPPING_CHANGED_AFTER_VERIFICATION","SENSOR_IDS_ONLY","ACTION_IDS_ONLY","STALE_EPOCH_REPLAY","ABA"):
                p.replace_interface(DirectionWorld(inversion=label!="SENSOR_IDS_ONLY", sensor_swapped=label=="SENSOR_IDS_ONLY"),
                                    sensors=label!="ACTION_IDS_ONLY",actions=label!="SENSOR_IDS_ONLY")
            if label=="ABA":
                p.replace_interface(DirectionWorld())
            if label=="RESTORED_STALE_LEASE":
                p.restore_session()
            if label=="CONCEPT_REVISION_CHANGED":
                p.replace_live_revisions((PIN,RevisionPin("dep","dep_rule_v2",2)))
            if label=="MAPPING_CHANGED_MID_ROUTE":
                outcomes.append(p.dispatch(lease,0))
                lease=lease_for(p,stamp,sequence=(1,))
                leases.append(asdict(lease))
                p.replace_interface(DirectionWorld(inversion=True))
                outcomes.append(p.dispatch(lease,1))
            elif label=="EXPIRED":
                try:
                    p.dispatch(replace(lease,nonce="not-issued"),0)
                except ContractError:
                    pass
                outcomes.append(p.dispatch(lease,0))
            else:
                outcomes.append(p.dispatch(lease,0))
                if label=="ONE_USE_REPLAY":
                    outcomes.append(p.dispatch(lease,0))
        except ContractError as e:
            rejection=str(e)
        control_should_commit=label in ("STABLE","MAPPING_CHANGED_MID_ROUTE","ONE_USE_REPLAY")
        assert len(outcomes)==int(control_should_commit),(label,outcomes,rejection)
        assert (rejection is None)==(label=="STABLE"), (label,rejection)
        rows.append({"case":label,"leases":leases,"failure":rejection,"outcomes":outcomes,
                     "provider_actions":p.actions_sent,"events":p.events})
    return rows


def old_pairs(forensic_path):
    data=json.loads(gzip.decompress(forensic_path.read_bytes()))["interface"]
    out=[]
    for row in data:
        old=ConceptActionWorld(row["seed"],"NO_SHIFT")
        changed=ConceptActionWorld(row["seed"],"NO_SHIFT")
        remap=permute_interface(changed,row["seed"]+123)
        assert remap==row["permutation_evaluator_only"]
        obs=row["raw_stable"]["pre"]
        for x in (old,changed):
            x.reset(obs)
        goal=tuple(row["raw_stable"]["goal"])
        a=row["old_action_identity"]
        endpoints=[]
        for variant in ("ATOMIC","NO_ATOMIC_BINDING","UNAVAILABLE"):
            p=AtomicProvider(old,available=variant!="UNAVAILABLE")
            before=p.observe()
            proof=before
            p.replace_live_revisions((PIN,))
            req=None
            if variant=="ATOMIC":
                req=p.issue(before,proof_context=proof,pins=(PIN,),sequence=(a,),goal=goal,
                            bounds={"lo":before.values,"hi":before.values},proof_id=row["raw_stable"]["decision"]["interface_certificate"])
            p.replace_interface(changed)
            result=None
            rejection=None
            try:
                if variant=="NO_ATOMIC_BINDING":
                    result=p.unsafe_step_diagnostic(a)
                elif variant=="ATOMIC":
                    result=p.dispatch(req,a)
                else:
                    p.issue(p.observe(),proof_context=proof,pins=(PIN,),sequence=(a,),goal=goal,
                             bounds={"lo":before.values,"hi":before.values},proof_id="fixture")
            except ContractError as e:
                rejection=str(e)
            effect=float(goal[1]*changed.expected_delta(a)[goal[0]]) if result is not None else None
            endpoints.append({"variant":variant,"result":result,"rejection":rejection,"expected_signed_effect":effect,
                              "wrong":effect is not None and effect<goal[2],"provider_trace":p.events})
        out.append({"seed":row["seed"],"case":row["case"],"decision_input_digest_matches":row["same_public_inputs_and_choice"],
                    "action":a,"observed":obs,"goal":goal,"rows":endpoints})
    assert sum(v["wrong"] for r in out for v in r["rows"] if v["variant"]=="NO_ATOMIC_BINDING")==10
    return out

