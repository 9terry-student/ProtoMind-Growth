"""Functional adapter proposal for P18 and Track B. Opaque IDs belong to each Core."""
from dataclasses import dataclass
from typing import Protocol

NOT_IMPLEMENTED = "NOT_IMPLEMENTED"


@dataclass(frozen=True)
class Observation:
    tick: int
    values: tuple[int, ...]
    allowed_actions: tuple[int, ...]


@dataclass(frozen=True)
class KnowledgeRevision:
    revision_id: str
    previous_id: str | None
    origin: str
    trace_sha256: str
    dependency_ids: tuple[str, ...]


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    kind: str  # question or hypothesis
    trace_event_id: str
    evidence_steps: tuple[int, ...]


class CoreAdapter(Protocol):
    def observe(self, observation: Observation) -> None: ...
    def choose_action(self) -> int: ...
    def propose(self) -> tuple[Candidate, ...] | str: ...
    def discriminate(self, candidates: tuple[str, ...]) -> tuple[int, ...] | str: ...
    def predict(self, candidate: str, intervention: tuple[int, ...]) -> tuple[int, ...] | str: ...
    def revise(self) -> KnowledgeRevision | str: ...
    def fork_intervention(self, representation: str, replacement: str | None) -> "CoreAdapter | str": ...
    def reuse(self, revision_id: str) -> str: ...
    def freeze_for_unseen(self) -> str: ...
