"""A formation history is not the current referral index.

Only successful formation operations append events. Retiring a rule can
remove it from routing, never from an earlier joint receipt. Singletons
left in routing are not newly inferred single-parent proofs.
"""
from copy import deepcopy
from hashlib import sha256
import json

from .verifier import dumps_strict_json

SCHEMA = "pure-sk/joint-history-candidate/1"
EMPTY = {"edges": [], "refs": [], "debt": [], "uncertain": {}}


def canonical(x):
    return dumps_strict_json(x, sort_keys=True, separators=(",", ":")).encode("utf8")


def checksum(x):
    return sha256(canonical(x)).hexdigest()


def exact(p, message):
    if not p:
        raise ValueError(message)


def joint(c):
    from .core import eq_key_str
    return eq_key_str(*c)


def pkey(p):
    return joint(p)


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


def project(previous, events, held):
    graph = {(c, tuple(ps)) for c, ps in previous}
    graph.update((e["child"], tuple(e["parents"])) for e in events if e["parents"])
    surviving = {
        (c, reduced) for c, ps in graph if c in held and
        (reduced := tuple(x for x in ps if x in held))
    }
    return [[c, list(p)] for c, p in sorted(surviving)]


def operation(d):
    """Store the change and the actual ordered role list, not an implication."""
    fields = ("action", "orig_lhs", "orig_rhs", "new_lhs", "new_rhs", "revision_parents")
    return {name: d[name] for name in fields if name in d}


class FormationMemory:
    def __init__(self, host, projection=None, legacy=None):
        self.host = host
        routing = deepcopy(EMPTY if projection is None else projection)
        self.edges = {(c, tuple(ps)) for c, ps in routing["edges"]}
        self.debt = list(routing["debt"])
        self.uncertain = {k: tuple(v) for k, v in routing["uncertain"].items()}
        self.registrations = Registrations.restore(host._online_endo_state, routing["refs"])
        self.events, self.changes = [], []
        self.origin = deepcopy(legacy) if legacy is not None else {
            "kind": "FRESH", "period": 0, "seed": host.cfg.seed, "prior_projection": []}
        self._pages = []
        self._tip = checksum([SCHEMA, self.origin])
        self.new_record = None

    def attach(self, extractor):
        if extractor is not None:
            extractor._formation = self

    def direct(self, ext, k, lhs, rhs, source, count):
        forms = self.registrations.roles(ext, k)
        exact(len(forms) == count and forms[0][0] == source, "incomplete selected ground roles")
        self.birth("extract", source, (lhs, rhs), (), {
            "generator": forms[0], "threshold_roles": forms,
            "witness_sample": list(ext.cand_witnesses[k]), "support": count})
        self.registrations.discard(k)

    def expansion(self, lhs, rhs, source, fields):
        typed = {k: fields[k] for k in ("parent_ground", "parent_refuted", "spec_tool_idx", "parent_cond", "role_receipt") if k in fields}
        self.birth("expand", source, (lhs, rhs), fields.get("parent_laws", ()), typed)

    def birth(self, lane, source, child, parents, typed):
        c = joint(child)
        ps = tuple(joint(p) for p in parents)
        if ps:
            self.edges.add((c, ps))
        self.events.append({"lane": lane, "source": source, "child": c,
                            "parents": list(ps), "typed": deepcopy(typed)})

    def native_revision(self, decision_log):
        for d in decision_log:
            a = d["action"]
            if a.startswith("DELETE_") or a == "DORMANT_DELETE_NOW_SHORT" or (
                    "new_lhs" in d and a.startswith("MODIFY_")):
                old = d["orig_lhs"], d["orig_rhs"]
                new = (d["new_lhs"], d["new_rhs"]) if "new_lhs" in d else None
                self.changes.append([a, joint(old), joint(new) if new is not None else None])
                if new is not None:
                    self.birth("revision", a, new, d.get("revision_parents", ()), {})

    def compact(self, held):
        # This is only the live routing projection. No history is pruned here.
        self.edges = {(c, p) for c, ps in self.edges if c in held and
                      (p := tuple(x for x in ps if x in held))}
        ext = self.host._online_endo_state
        self.registrations.suffix = {k: rs for k, rs in self.registrations.suffix.items()
                                     if k in ext.cand_eq and k not in ext.verified_cache}
        self.debt = [k for k in self.debt if k in held]
        self.uncertain = {k: s for k, s in self.uncertain.items() if k in held}

    def routing(self):
        ext = self.host._online_endo_state
        return {"edges": [[c, list(ps)] for c, ps in sorted(self.edges)],
                "refs": self.registrations.encode(ext) if ext is not None else [],
                "debt": list(self.debt), "uncertain": {k: list(v) for k, v in self.uncertain.items()}}

    @property
    def due(self):
        return self.origin["period"] + 4 * (len(self._pages) + 1)

    def finish(self, tick, record, decisions):
        exact(tick == self.due, "off-schedule, repeated or skipped review")
        page = {
            "period": tick, "previous": self._tip,
            "receipts": self.events,
            "native": [operation(d) for d in decisions],
            "changes": self.changes,
            "assessment": [{k: v[k] for k in ("target", "pool", "epoch", "action", "witness")}
                           for v in record["visits"]],
            "reached": record["reached"], "waves": record["waves"], "held": record["held_out"]
        }
        # A detached JSON image cannot be mutated by a later pool edit or an audit reader.
        frame = canonical(page)
        self._pages.append(frame)
        self._tip = sha256(frame).hexdigest()
        self.new_record = record
        self.events, self.changes = [], []

    def history(self):
        return [json.loads(x) for x in self._pages]

    def export(self, state):
        from .core import _strip_wall_clock
        exact(self.due - 4 == state["completed_periods"] // 4 * 4 and
              not self.events and not self.changes, "incomplete review")
        body = {"schema": SCHEMA, "origin": deepcopy(self.origin), "pages": self.history(),
                "tip": self._tip, "routing": self.routing(),
                "state": checksum(_strip_wall_clock(state))}
        return {**body, "seal": checksum(body)}

    @classmethod
    def import_legacy(cls, host, state, projection, source):
        # Never convert a legacy routing edge into a historical proof.
        exact(source == checksum([state, projection]) and state["completed_periods"] % 4 == 0,
              "wrong or incomplete legacy seam")
        origin = {"kind": "LEGACY_ROUTING_ONLY", "period": state["completed_periods"],
                  "seed": host.cfg.seed, "source": source, "prior_projection": deepcopy(projection["edges"])}
        x = cls(host, projection, origin)
        exact(x.routing() == projection, "noncanonical legacy routing")
        x.attach(host._online_endo_state)
        return x

    @classmethod
    def restore(cls, host, state, payload):
        from .core import _strip_wall_clock
        body = {k: v for k, v in payload.items() if k != "seal"}
        exact(payload["schema"] == SCHEMA and payload["seal"] == checksum(body) and
              payload["state"] == checksum(_strip_wall_clock(state)), "changed memory/state")
        o = payload["origin"]
        exact(o["kind"] in {"FRESH", "LEGACY_ROUTING_ONLY"} and o["seed"] == host.cfg.seed and
              o["period"] % 4 == 0 and 0 <= o["period"] <= host.completed_periods, "wrong origin")
        if o["kind"] == "FRESH":
            exact(o["period"] == 0 and o["prior_projection"] == [], "fabricated earlier roles")
        else:
            exact(isinstance(o.get("source"), str) and len(o["source"]) == 64, "unbound legacy route")
        x = cls(host, payload["routing"], o)
        route = o["prior_projection"]
        for page in payload["pages"]:
            exact(page["period"] == x.due and page["previous"] == x._tip, "missing/reordered joint history")
            held = {k for group in page["held"] for k in group}
            route = project(route, page["receipts"], held)
            frame = canonical(page)
            x._pages.append(frame)
            x._tip = sha256(frame).hexdigest()
        exact(x._tip == payload["tip"] and x.due - 4 == host.completed_periods // 4 * 4,
              "incomplete formation sequence")
        exact(x.routing() == payload["routing"] and route == payload["routing"]["edges"], "routing is not its projection")
        x.attach(host._online_endo_state)
        return x
