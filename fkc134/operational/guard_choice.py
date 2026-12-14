"""Choose within a supplied stock PUSH menu using a single guarded model."""

from .formation import checksum, exact
from .forward import project


def offer(seed, period, ep, f, before, bank, cut, actions, ordinary, cache,
          current, read, bounded, digest, known, cost):
    exact(all(type(v) is int for v in (seed, period, ep, f, before, bank, cut, ordinary))
          and 17 <= period <= 24 and ep >= 1 and cut == 4 * ((period - 1) // 4)
          and 2 <= f < bank and before == len(cache), "invalid trial coordinates")
    exact(isinstance(actions, list) and 1 <= ordinary <= len(actions) <= 38
          and all(type(x) is int and 0 <= x < bank for x in actions)
          and len(set(actions)) == len(actions), "invalid trial menu")
    learner = (current.get(f) or {}).get("learner")
    exact(isinstance(learner, dict) and learner.get("guard") and "code" in learner
          and type(learner.get("n")) is int and learner["n"] > 0, "missing guarded learner")

    # Self and measured pushes remain legal ordinary draws but are not tested.
    slate = [(a, x) for a, x in enumerate(actions, 1) if x != f and (f, x) not in cache]
    exact(len(slate) >= 2, "insufficient trial menu")
    unmasked = dict(learner, guard=None)
    model = checksum([learner["code"], learner["guard"]])
    tests, within, rejected = [], [], []
    for a, x in slate:
        operand = read(x)
        ls, lw = project(learner, operand, bounded, cost, "trial_L")
        xs, xw = project(unmasked, operand, bounded, cost, "trial_X")
        exact(xs in ("available", "missing", "bound") and (xs == "available") == (xw is not None),
              "invalid unmasked projection")
        exact((ls == "outside" and lw is None) or (ls == xs and lw == xw),
              "guard changed the projected answer")

        new = bool(xw is not None and xw not in known)
        tests.append([a, ls, xs, digest(xw) if xw is not None else None, new])
        if new:
            rank = checksum(["F134/order", seed, period, ep, f, x])
            pool = within if ls == "available" else rejected
            pool.append((rank, a))

    W = min(within)[1] if within else None
    R = min(rejected)[1] if rejected else None
    lot, chosen = None, ordinary
    if W is not None:
        lot = "WRN"[int(checksum(["F134/lot", seed, period, ep]), 16) % 3]
        if lot == "W":
            chosen = W
        elif lot == "R" and R is not None:
            chosen = R

    data = dict(period=period, ep=ep, step=7, f=f, before=before, bank=bank, cut=cut,
                model=model, ordinary=ordinary, tests=tests, W=W, R=R, lot=lot, chosen=chosen)
    return dict(data=data, seal=checksum(data))
