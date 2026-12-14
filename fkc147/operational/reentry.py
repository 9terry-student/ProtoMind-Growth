"""Compare current receivers with their actual pre-revision learners."""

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
        h not in challenged, checksum(["head144", seed, period, ep, y, h]), h))[:16]
    pairs, versions = [], []
    for h in order:
        live = current[h]["learner"]
        prior = previous[h]["learner"] if h in challenged else live
        pairs.append((h, live, prior))
        versions.append([h, checksum([live["code"], live.get("guard")]),
                         checksum([prior["code"], prior.get("guard")])])
    version = checksum(versions)

    B, R = None, None
    operand, tests = read(y), []
    for h, live, prior in pairs:
        # Both projections are required, including when prior is live.
        ls, lw = project(live, operand, bounded, cost, "return_L")
        cs, cw = project(prior, operand, bounded, cost, "return_C")
        for program, state, word in ((live, ls, lw), (prior, cs, cw)):
            exact(state in ("available", "missing", "bound", "outside")
                  and (state != "outside" or bool(program.get("guard")))
                  and (state == "available") == (word is not None), "invalid return reading")
        exact(ls == cs or (h in challenged and "outside" in (ls, cs)),
              "inconsistent return states")

        # Compare actual co-emitted words without recursing into deep syntax.
        if lw is not None and cw is not None and lw is not cw:
            pending = [(lw, cw)]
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

        shared = lw if lw is not None else cw
        new = bool(shared is not None and shared not in known)
        tests.append([h, ls, cs, digest(shared) if shared is not None else None, new])
        if new and cs == "available" and B is None:
            B = h
        if new and ls == "available" and R is None:
            R = h

    target, lot, word, rows = None, None, [], []
    if R is not None and B is not None:
        if R != B:
            first = next(t for t in tests if t[0] in (R, B))
            exact(first[0] in challenged and first[2 if first[0] == R else 1] == "outside",
                  "invalid return disagreement")
        coin = checksum(["lot144", seed, period, ep, y, before, bank])
        lot = "RB"[int(coin, 16) % 2]
        target = R if lot == "R" else B
        word, rows = map(list, paths[y])
    data = dict(period=period, ep=ep, y=y, before=before, bank=bank, ordinary=ordinary,
                version=version, total=total, width=len(panel), tests=tests,
                R=R, B=B, target=target, lot=lot, word=word, rows=rows)
    return dict(data=data, seal=checksum(data))
