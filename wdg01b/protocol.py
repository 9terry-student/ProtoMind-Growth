"""Typed research adapter for the pinned, externally designed InquiryCore."""
from dataclasses import dataclass
from typing import Protocol

NOT_IMPLEMENTED = "NOT_IMPLEMENTED"


@dataclass(frozen=True)
class Observation:
    values: tuple[int, ...]
    step: int


@dataclass(frozen=True)
class PriorManifest:
    source_sha256: str
    sensors: int
    actions: int


class CoreAdapter(Protocol):
    def initialize(self, prior_manifest: PriorManifest, seed: int) -> dict: ...
    def observe(self, observation: Observation) -> None: ...
    def propose_question(self) -> dict | None: ...
    def propose_competing_hypotheses(self) -> list[dict]: ...
    def choose_intervention(self, action_budget: int) -> dict: ...
    def predict_before_observation(self, context: dict) -> dict: ...
    def update_from_evidence(self, observation: Observation) -> dict: ...
    def export_knowledge_revision(self) -> dict: ...
    def export_provenance_trace(self) -> dict: ...
