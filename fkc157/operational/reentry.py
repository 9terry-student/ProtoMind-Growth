"""Compare a split or concentrated slate on four fixed near/far pairs."""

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

    keys = ("return_history", "return_scan", "return_visits", "return_pairs",
            "return_L_calls", "return_L_weight", "return_C_calls", "return_C_weight",
            "return_inputs", "return_comparisons")
    exact(isinstance(cost, dict) and all(k in keys for k in cost
          if isinstance(k, str) and k.startswith("return_")), "invalid return costs")
    for key in keys:
        exact(type(cost.get(key, 0)) is int and cost.get(key, 0) >= 0, "invalid return counter")
    exact(cost.get("return_C_calls", 0) == cost.get("return_C_weight", 0) == 0,
          "unexpected continuation charge")
    exact(max(period, ep, before, bank, ordinary) < 10**12, "oversized return context")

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
    middle = 25 <= period <= 28
    groups = {h: ([], []) for h in menu} if middle else {}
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
            if middle:
                near, far = groups[h]
                (far if len(word) == 7 else near).append(y)
            else:
                heads.append(h)
        if len(heads) >= 2:
            total += 1
            rank = (not any(h in challenged for h in heads),
                    checksum(["operand144", seed, period, ep, y]), y)
            if best is None or rank < best:
                best, panel = rank, heads

    # Freeze the entire ordered slate and its version before the first read.
    look = []
    if middle:
        eligible = [h for h, (near, far) in groups.items() if len(near) >= 4 and len(far) >= 4]
        total = len(eligible)
        if total < 4:
            return None
        anchor = min(eligible, key=lambda h: (
            h not in challenged, checksum(["receiver157", seed, period, ep, h]), h))
        others = sorted((h for h in eligible if h != anchor), key=lambda h: (
            checksum(["others157", seed, period, ep, anchor, h]), h))[:3]

        # The same four heads determine both layouts, without replacements.
        near, far = map(set, groups[anchor])
        for h in others:
            near.intersection_update(groups[h][0])
            far.intersection_update(groups[h][1])
        if len(near) < 4 or len(far) < 4:
            return None
        width = len(near) + len(far)

        def source_rank(x):
            return checksum(["source157", seed, period, ep, anchor, x]), x

        left = sorted(near, key=source_rank)[:4]
        right = sorted(far, key=source_rank)[:4]
        look = [[x, len(paths[x][0])] for x in left + right]
        y = left[0]  # Display only unless the inner lottery selects an input.
        layout_coin = checksum(["layout157", seed, period, ep, anchor, before, bank])
        layout = "SC"[int(layout_coin, 16) % 2]
        heads = [anchor] + others if layout == "S" else [anchor] * 4
        slots = list(zip(heads * 2, left + right))
    else:
        if best is None:
            return None
        y = best[2]
        width = len(panel)
        order = sorted(panel, key=lambda h: (
            h not in challenged, checksum(["head144", seed, period, ep, y, h]), h))[:8]
        slots = [(h, y) for h in order]

    # Compact ASCII JSON, including seal: 165 bytes for keys and delimiters
    # of both objects, 11*12 for scalar IDs/counts or null, lot <=4, hashes
    # 2*66, word <=22, rows <=40, tests <=8*99+9, look <=8*16+9, cue <=5.
    # Thus at most 1438 bytes (limit 2249). All h,y < bank, rows < before.
    exact(0 < total < 10**12 and 0 < width < 10**12, "oversized return panel")
    ranked, versions = [], []
    for h, x in slots:
        live = current[h]["learner"]
        signature = checksum([live["code"], live.get("guard")])
        ranked.append((h, x, live))
        versions.append([h, x, signature] if middle else [h, signature])
    version = checksum(versions)
    emitted = {}

    def screen(live, term):
        state, prediction = project(live, term, bounded, cost, "return_L")
        exact(type(state) is str and state in ("available", "missing", "bound", "outside")
              and (state != "outside" or bool(live.get("guard")))
              and (state == "available") == (prediction is not None), "invalid return reading")
        if prediction is None:
            return state, None, False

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
        return state, name, prediction not in known

    tests = []
    for index, (h, x, live) in enumerate(ranked):
        if middle or index == 0:
            operand = read(x)
            cost["return_inputs"] += 1
        state, name, new = screen(live, operand)
        tests.append([h, state, name, new])

    cue = lot = target = None
    if middle:
        match = None
        for i in range(4):
            j = i + 4
            cost["return_comparisons"] += 1
            if not (tests[i][3] and tests[j][3]):
                continue
            rank = (tests[i][2] == tests[j][2], i)
            if match is None or rank < match:
                match = rank
        if match is not None:
            _, i = match
            j = i + 4
            cue = [i, j]
            target = tests[i][0]
            coin = checksum(["lot157", seed, period, ep, target, look[i][0], look[j][0],
                             before, bank])
            lot = "RB"[int(coin, 16) % 2]
            y = look[i if lot == "R" else j][0]
    else:
        target = next((h for h, _, _, new in tests if new), None)
        if target is not None:
            coin = checksum(["lot144", seed, period, ep, y, before, bank])
            lot = "RB"[int(coin, 16) % 2]

    word, rows = [], []
    if target is not None:
        word, rows = map(list, paths[y])
    data = dict(period=period, ep=ep, y=y, before=before, bank=bank, ordinary=ordinary,
                version=version, total=total, width=width, tests=tests, look=look, cue=cue,
                R=target, B=target, target=target, lot=lot, word=word, rows=rows)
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
