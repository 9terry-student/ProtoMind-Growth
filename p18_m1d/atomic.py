"""Linearized simulator dispatch and its observation/evidence preconditions."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from threading import Lock
from uuid import uuid4


class ContractError(RuntimeError):
    pass


@dataclass(frozen=True)
class InterfaceEpoch:
    provider: str
    epoch: str
    sensor_version: int
    action_version: int


@dataclass(frozen=True)
class Observation:
    interface: InterfaceEpoch
    session: str
    episode: int
    state_serial: int
    values: tuple[float, ...]


@dataclass(frozen=True)
class RevisionPin:
    concept_id: str
    rule_id: str
    revision_id: int


@dataclass(frozen=True)
class AtomicExecutionLease:
    nonce: str
    origin: Observation
    pins: tuple[RevisionPin, ...]
    sequence: tuple[int, ...]
    goal: tuple[int, int, float]
    scope_lo: tuple[float, ...]
    scope_hi: tuple[float, ...]
    effect_proof_id: str
    expires_tick: int


class AtomicProvider:
    """Owns the semantics and world. Reconfiguration, reset and dispatch share one lock.

    The controller is trusted to publish live model revisions and verified decisions.
    Its authority is distinct from the provider's mapping guarantee.
    """

    def __init__(self, world, *, available=True, cloneable=True, state_contract="EPISODE_ONLY"):
        self._world = copy.deepcopy(world)
        self._lock = Lock()
        self._identity, self._session = uuid4().hex, uuid4().hex
        self._interface = InterfaceEpoch(self._identity, uuid4().hex, 1, 1)
        self._available, self._cloneable = available, cloneable
        self.state_contract = state_contract
        self._episode, self._serial, self._tick = 0, 0, 0
        self._issued = {}
        self._pins = set()
        self.actions_sent = 0
        self.events = []

    def _view(self):
        return Observation(self._interface, self._session, self._episode, self._serial,
                           tuple(float(k) for k in self._world.state))

    def observe(self):
        with self._lock:
            return self._view()

    def start_episode(self, *, initializer):
        """Trusted simulator reset. The initializer configures state and noise, not semantics."""
        with self._lock:
            result = initializer(self._world)
            self._episode += 1
            self._serial += 1
            self._tick += 1
            self._issued.clear()
            return self._view(), result

    def replace_interface(self, world, *, sensors=True, actions=True):
        with self._lock:
            self._world = copy.deepcopy(world)
            old = self._interface
            self._interface = InterfaceEpoch(self._identity, uuid4().hex,
                                             old.sensor_version + int(sensors), old.action_version + int(actions))
            self._serial += 1
            self._tick += 1
            self.events.append({"event":"INTERFACE_REPLACED", "before":asdict(old), "after":asdict(self._interface)})
            return self._interface

    def restore_session(self):
        with self._lock:
            self._session = uuid4().hex
            self._issued.clear()
            self._tick += 1
            self.events.append({"event": "SESSION_ROTATED"})

    def replace_live_revisions(self, pins):
        with self._lock:
            self._pins = set(pins)

    def verification_surface(self):
        with self._lock:
            if not self._available:
                raise ContractError("EXECUTION_CONTRACT_UNAVAILABLE")
            if not self._cloneable:
                raise ContractError("REPEATED_START_UNAVAILABLE")
            return self._view(), copy.deepcopy(self._world)

    def finalize_verification(self, stamp):
        with self._lock:
            if stamp != self._view():
                raise ContractError("VERIFICATION_CONTEXT_CHANGED")
            return stamp

    def issue(self, origin, *, proof_context, pins, sequence, goal, bounds, proof_id, ttl=2):
        with self._lock:
            if not self._available:
                raise ContractError("EXECUTION_CONTRACT_UNAVAILABLE")
            if (origin != self._view() or proof_context.interface != self._interface
                    or proof_context.session != self._session):
                raise ContractError("STALE_EPOCH_OR_STATE")
            if proof_context.episode != origin.episode and self.state_contract != "OBSERVABLE_MARKOV":
                raise ContractError("STALE_EFFECT_CONTEXT")
            if not pins or not set(pins) <= self._pins:
                raise ContractError("REVISION_REVOKED")
            lo, hi = tuple(bounds["lo"]), tuple(bounds["hi"])
            seq, goal_tuple = tuple(sequence), tuple(goal)
            if (not seq or any(type(a) is not int or not 0 <= a < self._world.ACTIONS for a in seq)
                    or len(lo) != len(origin.values) or len(hi) != len(lo)
                    or not all(a <= x <= b for x, a, b in zip(origin.values, lo, hi))
                    or not proof_id or ttl < 1):
                raise ContractError("INVALID_EXECUTION_SCOPE")
            lease = AtomicExecutionLease(uuid4().hex, origin, tuple(pins), seq, goal_tuple,
                                         lo, hi, proof_id, self._tick+ttl)
            self._issued[lease.nonce] = lease
            return lease

    def dispatch(self, lease, action):
        """The check and world.step happen in the same critical section."""
        with self._lock:
            if not self._available:
                raise ContractError("EXECUTION_CONTRACT_UNAVAILABLE")
            self._tick += 1
            registered = self._issued.pop(lease.nonce, None)
            if registered != lease:
                raise ContractError("LEASE_UNKNOWN_OR_CONSUMED")
            live = self._view()
            if live.interface != lease.origin.interface or live.session != lease.origin.session:
                raise ContractError("STALE_EPOCH_OR_SESSION")
            if self._tick > lease.expires_tick:
                raise ContractError("LEASE_EXPIRED")
            if not set(lease.pins) <= self._pins:
                raise ContractError("REVISION_REVOKED")
            if live != lease.origin or action != lease.sequence[0]:
                raise ContractError("STATE_OR_ACTION_CHANGED")
            # A lease is spent before the simulator call, including on exceptions.
            # Increment the serial first so a partial simulator exception cannot revive a stale observation.
            self._serial += 1
            self.actions_sent += 1
            post = tuple(float(x) for x in self._world.step(action))
            self.events.append({"event":"ATOMIC_ACTION","epoch":asdict(live.interface),
                                "action":action,"lease":lease.nonce,"proof":lease.effect_proof_id,
                                "pre":live.values, "post":post})
            return post

    def unsafe_step_diagnostic(self, action):
        """Only evaluator counterfactuals and learning probes use this unqualified lane."""
        with self._lock:
            self.actions_sent += 1
            self._serial += 1
            self._tick += 1
            return tuple(float(x) for x in self._world.step(action))
