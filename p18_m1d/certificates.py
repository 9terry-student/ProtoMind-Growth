"""Reusable randomized effects on independently verified numerical origins."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from math import isfinite

from p18_m0_unified.core_unified import digest
from p18_m1c.evidence import project

from .atomic import Observation, RevisionPin


def pins_for(core, claim):
    if claim is None or claim not in core.records or not core._available(core.records[claim]):
        return ()
    seen = set()
    pins = []
    def visit(key):
        if key in seen:
            return True
        seen.add(key)
        node = core.records.get(key)
        if node is None or not core._available(node):
            return False
        pins.append(RevisionPin(node["concept_id"],node["rule_id"],node["revision_id"]))
        return all(visit(child) for child, _ in node["depends_on"])
    return tuple(pins) if visit(claim) else ()


def live_pins(core):
    return {pin for key in core.records for pin in pins_for(core,key)}


@dataclass(frozen=True)
class QualifiedEffectCertificate:
    certificate_id: str
    family_id: str
    effect_kind: str
    proof_context: Observation
    pins: tuple[RevisionPin, ...]
    sequence: tuple[int, ...]
    target: int
    direction: int
    certified_minimum: float
    independent_blocks: int
    reliability_lower: float
    contrast_lower: float
    forecast_mse: float
    raw_provenance_sha256: str
    state_basis: str
    source: str


class EvidenceBank:
    """A family admits a finite set of independently calibrated anchors, never its hull."""

    def __init__(self):
        self.entries = []
        self.events = []
        self.attempted = set()

    def _active(self, item, core, origin, markov):
        cert, info = item
        return (cert.proof_context.interface == origin.interface and cert.proof_context.session == origin.session
                and (markov or cert.proof_context.episode == origin.episode)
                and pins_for(core,info["plan"]["claim"]) == cert.pins)

    def lookup(self, core, origin, goal, markov):
        target, sign, floor = goal
        for item in reversed(self.entries):
            cert, info = item
            if (self._active(item,core,origin,markov) and cert.target == target and cert.direction == sign
                    and cert.certified_minimum >= floor and cert.proof_context.values == origin.values):
                selected = copy.deepcopy(info)
                selected["plan"]["goal"] = list(goal)
                self.events.append({"event":"CERTIFICATE_HIT","certificate":cert.certificate_id,
                                    "origin":origin.values,"goal":goal,"source":cert.source})
                return cert,selected
        return None

    def sibling_plan(self, core, origin, goal, quota, *, markov, radius=0.16):
        if not markov:
            return None
        target, sign, floor = goal
        for item in reversed(self.entries):
            cert, info = item
            if not self._active(item,core,origin,markov) or cert.target != target or cert.direction != sign:
                continue
            distance = max(abs(a-b) for a,b in zip(origin.values,cert.proof_context.values,strict=True))
            if distance == 0 or distance > radius:
                continue
            plan = copy.deepcopy(info["plan"])
            if plan["planned_cost"] > quota:
                continue
            node = core.records[plan["claim"]]
            source_cell = core.cell(node,plan["start"])
            outputs = [project(plan["dynamics"],q,list(origin.values)) for q in plan["routes"]]
            # Candidate grouping is selected before the fresh matched blocks.
            if source_cell != core.cell(node, origin.values):
                continue
            new_pred = [sign*core.predict_record(node,p) for p in outputs]
            if new_pred[0] < floor+0.03 or new_pred[0]-new_pred[1] < 0.35:
                continue
            plan.update(start=list(origin.values), goal=list(goal), predictions=new_pred,
                        proposed_from=cert.certificate_id, family=cert.family_id)
            self.events.append({"event":"SIBLING_CALIBRATION_PROPOSED","certificate":cert.certificate_id,
                                "max_origin_distance":distance, "goal":goal})
            return plan
        return None

    def reserve_test(self, plan, origin):
        fingerprint = digest([asdict(origin.interface),origin.session,origin.values,
                              plan["claim"],plan["revision"],plan["routes"],plan["goal"]])
        if fingerprint in self.attempted:
            self.events.append({"event":"DUPLICATE_TEST_SKIPPED","fingerprint":fingerprint})
            return False
        self.attempted.add(fingerprint)
        return True

    def publish(self, core, origin, info):
        plan, proof = info["plan"],info["evaluation"]
        ref = pins_for(core,plan["claim"])
        if not proof["qualified"] or not ref or not all(isfinite(proof[k]) for k in (
                "conditional_success_lower","interaction_lower","locked_forecast_mse")):
            return None
        provenance = digest([plan,info["blocks"],proof])
        cert = QualifiedEffectCertificate(
            digest([provenance,asdict(origin),len(self.entries)]), plan.get("family",provenance),
            "RANDOMIZED_TWO_ROUTE_PROBE_VS_REFERENCE",origin,ref,
            tuple(plan["routes"][0]+[plan["action"]]),plan["goal"][0],plan["goal"][1],float(plan["goal"][2]),
            len(info["blocks"]),proof["conditional_success_lower"],proof["interaction_lower"],
            proof["locked_forecast_mse"],provenance,"INDEPENDENT_EXACT_ANCHOR",
            "CALIBRATED_SIBLING" if "proposed_from" in plan else "ORIGINAL_MATCHED_ANCHOR")
        self.entries.append((cert,copy.deepcopy(info)))
        self.events.append({"event":"CERTIFICATE_ISSUED","certificate":cert.certificate_id,
                            "family":cert.family_id,"source":cert.source})
        return cert
