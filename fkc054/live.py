"""Live observation of the pinned Core's real successful construction calls."""
from contextlib import contextmanager
from time import process_time_ns
import sys

from fkc053.live import key, pkey
from protomind_core.core import PersistentEndoState, ProtoMindCore

DIRECT = ("shared_abs", "erase_abs")
LGG = "plotkin_lgg"


class Registrations:
    """The missing suffix only. Native stores first witness, source, counters and grounds.

    The first direct registration occupies no additional state. For the first
    LGG registration, only the younger ground is missing. All later members
    of the counted family retain their exact order, multiplicity, and operator.
    An unmatched family is irrelevant to the selected native count; it
    cannot become the chosen family before the candidate is dropped.
    """
    def __init__(self):
        self.suffix = {}

    @staticmethod
    def candidate_keys(ext):
        if not ext.compact_storage or ext._track_active or ext.track_lineage:
            raise ValueError("unsupported extractor checkpoint policy")
        return sorted(k for k in ext.cand_eq
                      if k not in ext.verified_cache or
                      (k in ext.proved and k not in ext.verified_sup_meta))

    def capture(self, ext, k, source, ground, earlier):
        if k in ext.verified_cache:
            return
        selected = ext.cand_src[k]
        if (source == LGG) != (selected == LGG):
            return
        if ground not in ext.gk_pair or (earlier is not None and earlier not in ext.gk_pair):
            raise ValueError("candidate references a ground not held by the native extractor")
        if source == LGG:
            if earlier is None:
                raise ValueError("LGG is a joint, ordered two-ground construction")
            payload = (ground,) if ext.lgg_pair_sup[k] == 1 else (earlier, ground)
        elif source in DIRECT and earlier is None:
            if ext.cand_sup[k] == 1:
                return
            payload = (DIRECT.index(source), ground)
        else:
            raise ValueError("bad native role signature")
        self.suffix.setdefault(k, []).append(payload)

    def discard(self, k):
        self.suffix.pop(k, None)

    def roles(self, ext, k):
        source = ext.cand_src[k]
        first = tuple(pkey(ext.cand_witnesses[k][0]).split("=="))
        evidence = self.suffix.get(k, ())
        if first not in ext.gk_pair:
            raise ValueError("first witness is not a native ground")
        if source == LGG:
            if not evidence or len(evidence[0]) != 1 or any(len(x) != 2 for x in evidence[1:]):
                raise ValueError("ordered anti-unification ground evidence missing")
            forms = [(LGG, (first, evidence[0][0]))] + [(LGG, x) for x in evidence[1:]]
            total = ext.lgg_pair_sup[k]
        else:
            forms = [(source, (first,))] + [(DIRECT[x[0]], (x[1],)) for x in evidence]
            total = ext.cand_sup[k]
        if len(forms) != total:
            raise ValueError("source registration multiplicity mismatch")
        return [[tag, ["==".join(g) for g in terms]] for tag, terms in forms]

    def encode(self, ext):
        candidates = self.candidate_keys(ext)
        grounds = {g: i for i, g in enumerate(sorted(ext.gk_pair))}
        rows = []
        for i, k in enumerate(candidates):
            rec = self.suffix.get(k)
            if not rec:
                continue
            if k in ext.verified_cache:
                raise ValueError("already settled registration")
            if ext.cand_src[k] == LGG:
                data = [grounds[g] for inputs in rec for g in inputs]
            else:
                data = [2 * grounds[g] + tag for tag, g in rec]
            rows.append([i, data])
        if len(rows) != len(self.suffix):
            raise ValueError("orphaned registration reference")
        return rows

    @classmethod
    def restore(cls, ext, rows):
        obj = cls()
        candidates = obj.candidate_keys(ext) if ext is not None else []
        grounds = sorted(ext.gk_pair) if ext is not None else []
        prev = -1
        for i, data in rows:
            if type(i) is not int or not prev < i < len(candidates) or not data:
                raise ValueError("noncanonical candidate references")
            k = candidates[i]; prev = i
            if k in ext.verified_cache or any(type(v) is not int or v < 0 for v in data):
                raise ValueError("invalid pending provenance")
            if ext.cand_src[k] == LGG:
                if len(data) != 2 * ext.lgg_pair_sup[k] - 1 or max(data) >= len(grounds):
                    raise ValueError("bad LGG reference arity or range")
                obj.suffix[k] = [(grounds[data[0]],)] + [
                    (grounds[a], grounds[b]) for a, b in zip(data[1::2], data[2::2])]
            else:
                if len(data) != ext.cand_sup[k] - 1 or max(data) >= 2 * len(grounds):
                    raise ValueError("bad direct reference arity or range")
                obj.suffix[k] = [(x % 2, grounds[x // 2]) for x in data]
        if ext is not None:
            if any(k not in obj.suffix for k in candidates if k not in ext.verified_cache and
                   (ext.cand_src[k] == LGG or ext.cand_sup[k] > 1)):
                raise ValueError("missing nonredundant provenance references")
        return obj


class BirthMap(dict):
    def __init__(self, data, side):
        super().__init__(data)
        self.side = side

    def __setitem__(self, k, row):
        first = k not in self
        super().__setitem__(k, row)
        if not first:
            return
        frame = sys._getframe(1)
        if frame.f_code is not PersistentEndoState.update.__code__:
            raise RuntimeError("unexpected native extractor birth")
        l, r, _, src, count, w = row
        if src == "iter_lift":
            parent = self[frame.f_locals["pk"]][:2]
            self.side.birth("extract", src, (l, r), [parent], {})
        else:
            rs = self.side.registrations.roles(frame.f_locals["self"], k)
            if len(rs) != count or rs[0][0] != src:
                raise ValueError("bad native qualification count/role")
            self.side.birth("extract", src, (l, r), [], {
                "generator": rs[0], "threshold_roles": rs, "witness_sample": list(w), "support": count})
        self.side.registrations.discard(k)


@contextmanager
def native_taps(side):
    mon = sys.monitoring
    tag = 3
    update = PersistentEndoState.update.__code__
    reg = PersistentEndoState._reg_cand.__code__
    discard = PersistentEndoState._drop_cand_payload.__code__
    revise = ProtoMindCore.revise_knowledge_state.__code__
    ctor, = (c for c in ProtoMindCore.expand_equational_knowledge.__code__.co_consts
             if getattr(c, "co_name", None) == "_test_cand")

    def begin(_code, _offset):
        obj = sys._getframe(1).f_locals["self"]
        if not isinstance(obj.proved, BirthMap):
            obj.proved = BirthMap(obj.proved, side)

    def receive(code, _offset, value):
        q = sys._getframe(1).f_locals
        if code is reg and value is not None:
            t = process_time_ns()
            side.registrations.capture(q["self"], value, q["src"], q["gk"], q["gk_partner"])
            side.reg_ns += process_time_ns() - t
        elif code is discard:
            side.registrations.discard(q["k"])
        elif code is ctor and value:
            if q["st"].value != "PROVED" or q["k"] not in q["raw_proved"]:
                raise RuntimeError("expansion receipt without proof")
            extra = q["extra"]
            typed = {k: extra[k] for k in ("parent_ground", "parent_refuted", "spec_tool_idx", "parent_cond") if k in extra}
            side.birth("expand", q["src"], (q["ol"], q["or_"]), extra.get("parent_laws", []), typed)
        elif code is revise:
            for d in q["decision_log"]:
                a = d["action"]
                if a.startswith("DELETE_") or a == "DORMANT_DELETE_NOW_SHORT" or ("new_lhs" in d and a.startswith("MODIFY_")):
                    side.change(a, (d["orig_lhs"], d["orig_rhs"]),
                                (d["new_lhs"], d["new_rhs"]) if "new_lhs" in d else None,
                                d.get("revision_parents", []))

    mon.use_tool_id(tag, "FKC054 successful native operations")
    try:
        mon.register_callback(tag, mon.events.PY_START, begin)
        mon.set_local_events(tag, update, mon.events.PY_START)
        mon.register_callback(tag, mon.events.PY_RETURN, receive)
        for code in (reg, discard, ctor, revise):
            mon.set_local_events(tag, code, mon.events.PY_RETURN)
        yield
    finally:
        for code in (reg, discard, ctor, revise):
            mon.set_local_events(tag, code, 0)
        mon.set_local_events(tag, update, 0)
        mon.register_callback(tag, mon.events.PY_START, None)
        mon.register_callback(tag, mon.events.PY_RETURN, None)
        mon.free_tool_id(tag)


class Side:
    def __init__(self, core, saved=None):
        self.core = core
        saved = saved or {"edges": [], "refs": [], "debt": [], "uncertain": {}}
        self.edges = {(c, tuple(ps)) for c, ps in saved["edges"]}
        self.debt = list(saved["debt"])
        self.uncertain = {k: tuple(x) for k, x in saved["uncertain"].items()}
        self.registrations = Registrations.restore(core._online_endo_state, saved["refs"])
        self.events, self.changes = [], []
        self.form_ns = self.reg_ns = 0

    def birth(self, lane, source, child, parents, typed):
        t = process_time_ns()
        c, ps = pkey(child), tuple(pkey(x) for x in parents)
        if ps:
            self.edges.add((c, ps))
        self.form_ns += process_time_ns() - t
        # Only the scientific recorder receives this explicit receipt payload.
        self.events.append({"lane": lane, "source": source, "child": c, "parents": list(ps), "typed": typed})

    def change(self, action, old, new, parents):
        self.changes.append([action, pkey(old), pkey(new) if new is not None else None])
        if new is not None:
            self.birth("revision", action, new, parents, {})

    def compact(self, held):
        self.edges = {(c, p) for c, ps in self.edges if c in held and
                      (p := tuple(x for x in ps if x in held))}
        ext = self.core._online_endo_state
        # An alternative iterative attempt can settle a key without a candidate-payload
        # drop (including REFUTED/UNRESOLVED). No future candidate in this run can use it.
        self.registrations.suffix = {k: rs for k, rs in self.registrations.suffix.items()
                                     if k in ext.cand_eq and k not in ext.verified_cache}
        self.debt = [k for k in self.debt if k in held]
        self.uncertain = {k: s for k, s in self.uncertain.items() if k in held}

    def checkpoint(self):
        ext = self.core._online_endo_state
        return {"edges": [[c, list(ps)] for c, ps in sorted(self.edges)],
                "refs": self.registrations.encode(ext) if ext is not None else [],
                "debt": self.debt.copy(), "uncertain": {k: list(v) for k, v in self.uncertain.items()}}
