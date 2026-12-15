"""Passive full-reference accounting for matched witness omissions."""


def classify(rows):
    """Aggregate strictly ordered exposures without imputing missing masks."""
    if type(rows) is not list:
        raise ValueError("expected a list of exposures")
    excluded = dict(no_direct=0, no_x=0, missing_A=0, missing_B=0, missing_either=0)
    scores = dict(right=0, wrong=0, F=0, A=0, B=0)
    cells = {}
    flips = {
        kind: dict(right_admit=0, right_veto=0, wrong_admit=0, wrong_veto=0,
                   fresh_admit=0, fresh_veto=0)
        for kind in ("error_only", "correct_only", "shared", "same")
    }
    counts = dict(exposed=len(rows), direct=0, opportunity=0, error_only=0,
                  correct_only=0, shared=0, shield=0, target=0, construction=0)
    previous = None
    for row in rows:
        if type(row) is not list or len(row) != 6:
            raise ValueError("invalid exposure")
        at, f, a, z, rating, fresh = row
        if not (type(at) is list and len(at) == 3
                and all(type(i) is int for i in at)
                and 21 <= at[0] <= 32 and at[1] >= 1 and 0 <= at[2] <= 8
                and (previous is None or previous < at)):
            raise ValueError("invalid or out-of-order exposure position")
        previous = at
        if not (all(type(g) is int for g in (f, a, z)) and f in (-1, 1)
                and a in (-1, 0, 1) and z in (-1, 0, 1)):
            raise ValueError("invalid exposure gates")
        if not (type(rating) is str and rating in ("no_direct", "no_x", "right", "wrong")
                and type(fresh) is bool and (not fresh or rating == "right")):
            raise ValueError("invalid exposure rating or freshness")

        # Exclusions overlap. Count missing masks even on unrated exposures.
        excluded["missing_A"] += int(a == 0)
        excluded["missing_B"] += int(z == 0)
        excluded["missing_either"] += int(a == 0 or z == 0)
        if rating in ("no_direct", "no_x"):
            excluded[rating] += 1
            continue
        if a == 0 or z == 0:
            continue

        counts["direct"] += 1
        scores[rating] += 1
        wanted = 1 if rating == "right" else -1
        for channel, gate in (("F", f), ("A", a), ("B", z)):
            scores[channel] += int(gate == wanted)
        key = rating + ":" + "".join("+" if g == 1 else "-" for g in (f, a, z))
        cells[key] = cells.get(key, 0) + 1

        if a == z:
            kind = "same" if a == f else "shared"
        else:
            kind = "error_only" if f == a else "correct_only"
        if kind != "same":
            counts[kind] += 1
        action = "_admit" if f == 1 else "_veto"
        flips[kind][rating + action] += 1
        if fresh:
            flips[kind]["fresh" + action] += 1

    error = flips["error_only"]
    counts["opportunity"] = int(counts["direct"] >= 3 and scores["right"] > 0
                                and scores["wrong"] > 0)
    counts["shield"] = error["wrong_veto"]
    counts["construction"] = error["fresh_admit"]
    counts["target"] = int(counts["opportunity"] == 1
                           and error["wrong_veto"] > error["wrong_admit"]
                           and error["right_admit"] >= error["right_veto"])
    return dict(counts=counts, scores=scores, cells=cells, flips=flips, excluded=excluded)
