"""Record two successive forecasts before observing the first application."""

from .formation import checksum, exact
from .forward import project
from .domain import _prefix, _bucket, _role


def _unguarded(program):
    return dict(program, guard=None) if program is not None else None


def _scope(block, a, b):
    key = _prefix(a, 9) + "/" + _prefix(b, 5)
    return [key, _role(block["seed"], key), _bucket(block["tables"], key)]


def commit(block, f, x, g, models, read, bounded, digest, known, cost):
    if f < 2 or f == x or g is None or g < 2:
        return None

    left, right, outer = read(f), read(x), read(g)
    broad, early = block["G"], block["E"]
    inner_model = models.get(f, {}).get("learner")
    outer_model = models.get(g, {}).get("learner")
    versions, readings = {}, {}

    def record(label, program, operand):
        versions[label] = checksum([program["code"], program.get("guard")]) if program else None
        # A missing intermediate blocks its own continuation, not its peers.
        if operand is None:
            readings[label] = ["blocked", None, False]
            return None
        state, word = project(program, operand, bounded, cost, "twice_" + label)
        exact((state == "available") == (word is not None), "invalid twice projection")
        readings[label] = [state, digest(word) if word is not None else None,
                           bool(word is not None and word not in known)]
        return word

    pair = (left, right)
    first_g = record("G1", broad, pair)
    first_e = record("E1", early, pair)
    first_p = record("P1", inner_model, right)
    first_x = record("X1", _unguarded(inner_model), right)

    record("G2", broad, (outer, first_g) if first_g is not None else None)
    record("E2", early, (outer, first_e) if first_e is not None else None)
    record("P2", outer_model, first_p)
    record("X2", _unguarded(outer_model), first_x)
    record("SKIP", broad, (outer, right))
    record("HEAD", broad, (outer, left))

    return dict(cut=block["cut"], versions=checksum(versions), readings=readings,
                first=_scope(block, left, right),
                second=_scope(block, outer, first_g) if first_g is not None else None)
