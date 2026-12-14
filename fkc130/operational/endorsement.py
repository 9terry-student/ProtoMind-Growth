"""Record an eligible endorsement without drawing or choosing an action."""

from .formation import checksum, exact
from .domain import _prefix, _role, _bucket
from .forward import project


_LOTS = ("scope", "novelty", "ordinary")


def decide(block, at, f, x, read, bounded, digest, known, weights, base, u,
           ordinary, before, bank, paid, cost):
    """The caller has checked the route and both outcomes of the same draw."""
    left, right = read(f), read(x)
    key = _prefix(left, 9) + "/" + _prefix(right, 5)
    role = _role(block["seed"], key)
    bucket = _bucket(block["tables"], key)
    program = block["G"]
    if program is None or bucket[1] < 4:
        return None

    state, word = project(program, (left, right), bounded, cost, "endorse")
    if state != "available" or word in known:
        return None

    # Assignment follows eligibility and does not depend on the step or cell.
    period, episode, _ = at
    exact(episode >= 1, "endorsement episodes start at one")
    assignment = checksum(["endorsement", block["seed"], period, episode])
    scope = 2 * bucket[2] > bucket[1]
    return dict(at=list(at), cut=block["cut"], pair=[f, x], before=before,
                bank=bank, paid=list(paid), key=key, role=role, bucket=list(bucket),
                G=checksum(program["code"]), forecast=digest(word),
                weights=[float(z).hex() for z in weights], base=float(base).hex(),
                draw=u.hex(), lot=_LOTS[int(assignment, 16) % 3],
                views=[0 if scope else ordinary, 0, ordinary])
