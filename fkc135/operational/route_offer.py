"""Offer an existing two-PUSH route to a measured intermediate value."""

from .formation import checksum, exact
from .forward import project


def offer(seed, period, ep, f, before, bank, cut, actions, ordinary, cache,
          current, read, bounded, digest, known, cost):
    exact(all(type(v) is int for v in (seed, period, ep, f, before, bank, cut, ordinary))
          and 17 <= period <= 24 and ep >= 1 and cut == 4 * ((period - 1) // 4)
          and 2 <= f < bank and before == len(cache), "invalid route coordinates")
    exact(isinstance(actions, list) and 2 <= len(actions) <= 38 and 1 <= ordinary <= len(actions)
          and all(type(x) is int and 0 <= x < bank for x in actions),
          "invalid route menu")
    stock = set(actions)
    exact(len(stock) == len(actions), "duplicate route action")
    learner = (current.get(f) or {}).get("learner")
    exact(isinstance(learner, dict) and "code" in learner
          and type(learner.get("n")) is int and learner["n"] > 0, "missing route learner")

    # Route order is by action codes, independent of cache insertion order.
    cost["trial_pairs"] += len(actions) ** 2
    routes = {}
    for a, u in enumerate(actions, 1):
        for b, v in enumerate(actions, 1):
            y = cache.get((u, v))
            if y is None:
                continue
            exact(type(y) is int and 0 <= y < bank, "invalid route answer")
            if y != f and y not in stock and (f, y) not in cache:
                routes.setdefault(y, (a, b))
    if len(routes) < 2:
        return None

    def rank(y):
        return checksum(["F135/slate", seed, period, ep, f, y]), y

    slate = sorted(routes, key=rank)[:16]
    B, W = slate[0], None
    guarded = bool(learner.get("guard"))
    unmasked = dict(learner, guard=None)
    tests = []
    for y in slate:
        a, b = routes[y]
        operand = read(y)
        ls, lw = project(learner, operand, bounded, cost, "trial_L")
        xs, xw = project(unmasked, operand, bounded, cost, "trial_X")
        exact(xs in ("available", "missing", "bound") and (xs == "available") == (xw is not None),
              "invalid unmasked route projection")
        exact((ls == "outside" and guarded and lw is None) or (ls == xs and lw == xw),
              "inconsistent route projection")
        new = bool(xw is not None and xw not in known)
        tests.append([y, a, b, ls, xs, digest(xw) if xw is not None else None, new])
        if W is None and ls == "available" and new:
            W = y

    lot, chosen, following = None, ordinary, None
    if W is not None:
        lot = "WB"[int(checksum(["F135/lot", seed, period, ep]), 16) % 2]
        chosen, following = routes[W if lot == "W" else B]

    data = dict(period=period, ep=ep, step=5, f=f, before=before, bank=bank, cut=cut,
                model=checksum([learner["code"], learner.get("guard")]), guarded=guarded,
                ordinary=ordinary, tests=tests, W=W, B=B, lot=lot, chosen=chosen,
                next=following, total=len(routes))
    return dict(data=data, seal=checksum(data))
