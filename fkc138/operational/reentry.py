"""Match previous return paths to a blind proposal before reading any target."""

from .formation import checksum, exact
from .forward import project


def build(menu, cache, sources, cost):
    exact(isinstance(menu, list) and 2 <= len(menu) <= 38
          and all(type(x) is int and x >= 0 for x in menu)
          and len(set(menu)) == len(menu), "invalid return menu")
    exact(isinstance(cache, dict) and isinstance(sources, (set, frozenset))
          and all(type(y) is int and y >= 0 for y in sources), "invalid return inputs")
    exact(type(cost.get("return_scan", 0)) is int and cost.get("return_scan", 0) >= 0,
          "invalid scan counter")
    cost["return_scan"] += 3 * len(cache)
    best = {x: ((a,), ()) for a, x in enumerate(menu, 1)}
    for length in (3, 5, 7):
        for i, (pair, z) in enumerate(cache.items()):
            if length == 3:
                exact(type(pair) is tuple and len(pair) == 2
                      and all(type(x) is int and x >= 0 for x in pair)
                      and (z is None or type(z) is int and z >= 0), "invalid return row")
            if z is None:
                continue
            old = best.get(z)
            if old is not None and len(old[0]) < length:
                continue
            # Only shorter, already finalized operands can contribute here.
            left, right = best.get(pair[0]), best.get(pair[1])
            if left is None or right is None or len(left[0]) + len(right[0]) + 1 != length:
                continue
            word = left[0] + right[0] + (0,)
            if old is None or word < old[0]:
                best[z] = (word, left[1] + right[1] + (i,))
    return {y: path for y, path in best.items() if y in sources and len(path[0]) > 1}


def offer(seed, period, ep, h, before, bank, ordinary, paths, cache, current,
          read, bounded, digest, known, cost):
    exact(all(type(v) is int and v >= 0 for v in (seed, period, ep, h, before, bank, ordinary))
          and 25 <= period <= 28 and ep >= 1 and 2 <= h < bank
          and 1 <= ordinary <= min(38, bank) and before == len(cache), "invalid return context")
    exact(isinstance(paths, dict) and isinstance(cache, dict), "invalid return maps")
    learner = (current.get(h) or {}).get("learner")
    exact(isinstance(learner, dict) and "code" in learner
          and type(learner.get("n")) is int and learner["n"] > 0, "missing return learner")
    for key in ("return_visits", "return_L_calls", "return_L_weight"):
        exact(type(cost.get(key, 0)) is int and cost.get(key, 0) >= 0, "invalid return counter")

    cost["return_visits"] += len(paths)
    candidates = []
    limit = min(38, bank)
    for y, path in paths.items():
        exact(type(y) is int and 0 <= y < bank and type(path) is tuple and len(path) == 2,
              "invalid return source")
        word, rows = path
        exact(type(word) is tuple and len(word) in (3, 5, 7)
              and type(rows) is tuple and len(rows) == len(word) // 2
              and all(type(i) is int and 0 <= i < before for i in rows), "invalid return path")
        depth = 0
        for a in word:
            exact(type(a) is int and 0 <= a <= limit and (a or depth >= 2), "invalid return opcode")
            depth += 1 if a else -1
        exact(depth == 1, "incomplete return path")
        if y != h and (h, y) not in cache:
            candidates.append((checksum(["blind138", seed, period, ep, h, y]), y))
    if not candidates:
        return None

    # Fix the blind target and its length before any projection. Match the
    # entire ranked set first, so the limit applies only to same-length paths.
    candidates.sort()
    B = candidates[0][1]
    length = len(paths[B][0])
    matched = [y for _, y in candidates if len(paths[y][0]) == length]
    if len(matched) < 2:
        return None

    tests, R = [], None
    for y in matched[:16]:
        state, value = project(learner, read(y), bounded, cost, "return_L")
        exact(state in ("available", "missing", "bound", "outside")
              and (state != "outside" or bool(learner.get("guard")))
              and (state == "available") == (value is not None), "invalid return reading")
        new = bool(value is not None and value not in known)
        tests.append([y, state, digest(value) if value is not None else None, new])
        if R is None and new:
            R = y

    target, lot, word, rows = None, None, [], []
    if R is not None:
        coin = checksum(["lot138", seed, period, ep, h, before, bank])
        lot = "RB"[int(coin, 16) % 2]
        target = R if lot == "R" else B
        word, rows = map(list, paths[target])
    data = dict(period=period, ep=ep, h=h, before=before, bank=bank, ordinary=ordinary,
                version=checksum([learner["code"], learner.get("guard")]),
                total=len(candidates), width=len(matched), tests=tests, R=R, B=B,
                target=target, lot=lot, word=word, rows=rows)
    return dict(data=data, seal=checksum(data))
