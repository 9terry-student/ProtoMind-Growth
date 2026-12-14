"""Screen current receivers, then compare two hypothetical continuations."""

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
          previous, challenged, read, bounded, digest, known, cost):
    exact(all(type(v) is int and v >= 0 for v in (seed, period, ep, before, bank, ordinary))
          and 21 <= period <= 32 and ep >= 1 and before == len(cache), "invalid return context")
    exact(isinstance(menu, list) and 2 <= len(menu) <= 38 and 1 <= ordinary <= len(menu)
          and all(type(h) is int and 0 <= h < bank for h in menu)
          and len(set(menu)) == len(menu), "invalid return menu")
    exact(isinstance(paths, dict) and isinstance(cache, dict) and isinstance(current, dict)
          and isinstance(previous, dict) and isinstance(challenged, (set, frozenset)),
          "invalid return maps")
    for key in ("return_visits", "return_pairs", "return_L_calls", "return_L_weight",
                "return_C_calls", "return_C_weight"):
        exact(type(cost.get(key, 0)) is int and cost.get(key, 0) >= 0, "invalid return counter")

    # Check every challenged case, even if absent from the eventual panel.
    for h in challenged:
        exact(type(h) is int and 0 <= h < bank, "invalid challenged head")
        live = current.get(h, {}).get("learner")
        prior = previous.get(h, {}).get("learner")
        exact(isinstance(live, dict) and isinstance(prior, dict)
              and "code" in live and "code" in prior and live["code"] == prior["code"]
              and type(live.get("n")) is int and type(prior.get("n")) is int
              and live["n"] == prior["n"] > 0
              and live.get("guard") != prior.get("guard"), "invalid return revision")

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
            rank = (not any(h in challenged for h in heads),
                    checksum(["operand144", seed, period, ep, y]), y)
            if best is None or rank < best:
                best, panel = rank, heads
    if best is None:
        return None

    # Fix the panel and both versions before reading the operand.
    y = best[2]
    order = sorted(panel, key=lambda h: (
        h not in challenged, checksum(["head144", seed, period, ep, y, h]), h))[:8]
    # bank bounds every head and y; before bounds every physical row.
    # Menu/opcode/width and period are already tighter. In compact JSON
    # the tests use at most 801 bytes and look at most 741, including lists.
    exact(all(type(v) is int and 0 <= v < 10**12
              for v in (period, ep, y, before, bank, ordinary, total, len(panel))),
          "oversized return context")
    ranked, versions = [], []
    for h in order:
        live = current[h]["learner"]
        ranked.append((h, live))
        versions.append([h, checksum([live["code"], live.get("guard")])])
    version = checksum(versions)

    emitted = {}

    def screen(live, term, channel):
        state, prediction = project(live, term, bounded, cost, channel)
        exact(type(state) is str and state in ("available", "missing", "bound", "outside")
              and (state != "outside" or bool(live.get("guard")))
              and (state == "available") == (prediction is not None), "invalid return reading")
        if prediction is None:
            return state, None, False, None

        pending = [prediction]
        while pending:
            node = pending.pop()
            if type(node) is tuple:
                exact(len(node) in (1, 2), "invalid prediction arity")
                pending.extend(node)
            else:
                exact(type(node) is int and node >= 0, "invalid prediction leaf")
        name = digest(prediction)
        exact(type(name) is str and len(name) == 64
              and all(c in "0123456789abcdef" for c in name), "invalid prediction digest")
        for other_name, other in emitted.items():
            exact((name == other_name) == _same_prediction(prediction, other),
                  "inconsistent prediction digest")
        emitted[name] = prediction
        return state, name, prediction not in known, prediction

    operand = read(y)
    tests, candidates = [], []
    for h, live in ranked:
        state, name, new, prediction = screen(live, operand, "return_L")
        tests.append([h, state, name, new])
        if new and (not candidates or (len(candidates) == 1 and name != candidates[0][1])):
            candidates.append((h, name, prediction))

    B = R = candidates[0][0] if candidates else None
    look = []
    if 25 <= period <= 28 and len(candidates) == 2:
        scores = [set(), set()]
        for g, live in ranked[:4]:
            row = [g]
            for i, (_, source, term) in enumerate(candidates):
                state, name, new, _ = screen(live, term, "return_C")
                row.extend((state, name, new))
                if new and name != source:
                    scores[i].add(name)
            look.append(row)
        if len(scores[1]) > len(scores[0]):
            R = candidates[1][0]

    target, lot, word, rows = None, None, [], []
    if B is not None:
        coin = checksum(["lot144", seed, period, ep, y, before, bank])
        lot = "RB"[int(coin, 16) % 2]
        target = R if lot == "R" else B
        word, rows = map(list, paths[y])
    data = dict(period=period, ep=ep, y=y, before=before, bank=bank, ordinary=ordinary,
                version=version, total=total, width=len(panel), tests=tests, look=look,
                R=R, B=B, target=target, lot=lot, word=word, rows=rows)
    return dict(data=data, seal=checksum(data))


def _same_prediction(left, right):
    """Compare ordered syntax directly, without recursive tuple equality."""
    pending = [(left, right)]
    while pending:
        a, b = pending.pop()
        if type(a) is not type(b):
            return False
        if type(a) is tuple:
            if len(a) != len(b):
                return False
            pending.extend(zip(a, b))
        elif a != b:
            return False
    return True
