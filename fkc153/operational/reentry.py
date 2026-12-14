"""Issue a continuation forecast and consult it after the next review."""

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
          previous, challenged, read, bounded, digest, known, cost, cues):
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
    # With 12-digit integers and 64-hex digests, compact JSON is bounded by
    # 244 (20 keys and punctuation) + 132 (11 scalars) + 4 (lot) + 132
    # (version/seal) + 22 (word) + 40 (rows) + 801 (tests) + 401 (look)
    # + 97 (cue) = 1873 bytes, including both dictionaries.
    exact(all(type(v) is int and 0 <= v < 10**12
              for v in (period, ep, y, before, bank, ordinary, total, len(panel))),
          "oversized return context")
    ranked, versions = [], []
    for h in order:
        live = current[h]["learner"]
        ranked.append((h, live))
        versions.append([h, checksum([live["code"], live.get("guard")])])
    version = checksum(versions)

    middle = 25 <= period <= 28
    exact(type(cues) is dict and (middle or not cues), "invalid return cue map")
    for key in ("return_recall", "return_indexed"):
        exact(type(cost.get(key, 0)) is int and cost.get(key, 0) >= 0, "invalid cue counter")

    # Only the chosen operand can reveal a cue. Absence differs from a null entry.
    cue = None
    if middle:
        missing = object()
        entry = cues.get(y, missing)
        if entry is not missing:
            exact(type(entry) is list and len(entry) == 4, "invalid return cue")
            t0, ep0, g, stamp = entry
            exact(type(t0) is int and 21 <= t0 <= 24
                  and type(ep0) is int and 1 <= ep0 < 10**12
                  and type(g) is int and 2 <= g < bank
                  and type(stamp) is str and len(stamp) == 64
                  and all(c in "0123456789abcdef" for c in stamp), "invalid cue fields")
            cue = list(entry)
        cost["return_recall"] += 1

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
    tests, look = [], []
    B = first = None
    for h, live in ranked:
        state, name, new, prediction = screen(live, operand, "return_L")
        tests.append([h, state, name, new])
        if new and B is None:
            B, first = h, prediction

    R = B
    if period <= 24 and B is not None:
        # The first forecast is the sole hypothetical input. Issue only;
        # nothing in these rows can change this ticket's nominations.
        for g, live in ranked[:4]:
            state, name, new, _ = screen(live, first, "return_C")
            look.append([g, state, name, new])
    elif cue is not None:
        for h, state, name, new in tests:
            if h == cue[2] and state == "available" and new and name == cue[3]:
                R = h
                break

    target, lot, word, rows = None, None, [], []
    if B is not None:
        coin = checksum(["lot144", seed, period, ep, y, before, bank])
        lot = "RB"[int(coin, 16) % 2]
        target = R if lot == "R" else B
        word, rows = map(list, paths[y])
    data = dict(period=period, ep=ep, y=y, before=before, bank=bank, ordinary=ordinary,
                version=version, total=total, width=len(panel), tests=tests, look=look, cue=cue,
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
