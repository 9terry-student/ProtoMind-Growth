"""Compare receiver nominations with and without the learned applicability test."""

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


def offer(seed, period, ep, menu, before, bank, ordinary, paths, cache, current,
          read, bounded, digest, known, cost):
    exact(all(type(v) is int and v >= 0 for v in (seed, period, ep, before, bank, ordinary))
          and 21 <= period <= 32 and ep >= 1 and before == len(cache), "invalid return context")
    exact(isinstance(menu, list) and 2 <= len(menu) <= 38 and 1 <= ordinary <= len(menu)
          and all(type(h) is int and 0 <= h < bank for h in menu)
          and len(set(menu)) == len(menu), "invalid return menu")
    exact(isinstance(paths, dict) and isinstance(cache, dict) and isinstance(current, dict),
          "invalid return maps")
    for key in ("return_visits", "return_pairs", "return_L_calls", "return_L_weight",
                "return_X_calls", "return_X_weight"):
        exact(type(cost.get(key, 0)) is int and cost.get(key, 0) >= 0, "invalid return counter")

    cost["return_visits"] += len(paths)
    cost["return_pairs"] += len(paths) * len(menu)
    total, best, panel = 0, None, []
    for y, path in paths.items():
        exact(type(y) is int and 0 <= y < bank and type(path) is tuple and len(path) == 2,
              "invalid return source")
        word, rows = path
        exact(type(word) is tuple and len(word) in (3, 5, 7)
              and type(rows) is tuple and len(rows) == len(word) // 2
              and all(type(i) is int and 0 <= i < before for i in rows), "invalid return path")
        depth = 0
        for a in word:
            exact(type(a) is int and 0 <= a <= len(menu) and (a or depth >= 2),
                  "invalid return opcode")
            depth += 1 if a else -1
        exact(depth == 1, "incomplete return path")

        # Inspect every stock position, even after a second receiver is found.
        heads = []
        for h in menu:
            if (h, y) in cache or h < 2 or h == y:
                continue
            learner = (current.get(h) or {}).get("learner")
            if learner is None:
                continue
            exact(isinstance(learner, dict) and "code" in learner
                  and type(learner.get("n")) is int and learner["n"] > 0, "invalid return learner")
            heads.append(h)
        if len(heads) >= 2:
            total += 1
            rank = (checksum(["operand143", seed, period, ep, y]), y)
            if best is None or rank < best:
                best, panel = rank, heads
    if best is None:
        return None

    # Sample the operand and order its receivers before reading any syntax.
    y = best[1]
    order = sorted(panel, key=lambda h: (checksum(["head143", seed, period, ep, y, h]), h))[:16]
    B, R = None, None
    operand = read(y)
    tests, versions = [], []
    for h in order:
        learner = current[h]["learner"]
        code, guard = learner["code"], learner.get("guard")
        versions.append([h, checksum([code, guard]), checksum([code, None])])

        # Both calls are measured independently, even for an unguarded learner.
        ls, lw = project(learner, operand, bounded, cost, "return_L")
        xs, xw = project(dict(learner, guard=None), operand, bounded, cost, "return_X")
        exact(xs in ("available", "missing", "bound") and (xs == "available") == (xw is not None),
              "invalid unmasked return reading")
        exact((ls == xs or (ls == "outside" and bool(guard)))
              and (ls == "available") == (lw is not None),
              "invalid guarded return reading")

        # Compare emitted syntax itself, not digests or nested recursive calls.
        if lw is not None and lw is not xw:
            pending = [(lw, xw)]
            while pending:
                a, b = pending.pop()
                if a is b:
                    continue
                exact(type(a) is type(b), "different return constructors")
                if type(a) is tuple:
                    exact(len(a) == len(b), "different return arities")
                    pending.extend(zip(a, b))
                else:
                    exact(a == b, "different return leaves")

        new = bool(xw is not None and xw not in known)
        tests.append([h, ls, xs, digest(xw) if xw is not None else None, new])
        if new and B is None:
            B = h
        if new and ls == "available" and R is None:
            R = h

    target, lot, word, rows = None, None, [], []
    if R is not None:
        coin = checksum(["lot143", seed, period, ep, y, before, bank])
        lot = "RB"[int(coin, 16) % 2]
        target = R if lot == "R" else B
        word, rows = map(list, paths[y])
    data = dict(period=period, ep=ep, y=y, before=before, bank=bank, ordinary=ordinary,
                version=checksum(versions), total=total, width=len(panel), tests=tests,
                R=R, B=B, target=target, lot=lot, word=word, rows=rows)
    return dict(data=data, seal=checksum(data))
