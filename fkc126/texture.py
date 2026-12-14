"""Literal structure in already observed carry chains; no model execution.

A subtree match is a statement about recorded syntax, not a test of utility
or of extensional dependence. The unit of credit is one immediate chain.
"""
from hashlib import sha256
from itertools import combinations
import json


_ENDPOINTS = ("transform", "double", "fork", "contrast", "extension")
_CONTROLS = ("single", "early", "rival")
_WIDTHS = (1, 3, 5, 7)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _tokens(tree):
    """Preorder with negative constructor arities and nonnegative variables."""
    pending = [tree]
    while pending:
        node = pending.pop()
        if type(node) is int:
            _require(node >= 0, "negative relative variable")
            yield node
        else:
            _require(type(node) is tuple and len(node) in (1, 2), "invalid shape")
            yield -len(node)
            pending.extend(reversed(node))


def _occurrences(source, result):
    # Every token starts a node, and a complete arity-coded tree is
    # self-delimiting. Exact substring matches are therefore exactly the
    # literal node occurrences, including positions with equal contents.
    # Use a failure table to avoid recursive comparison on deep binder runs.
    pattern = list(_tokens(source))
    failure = [0] * len(pattern)
    i = 0
    for j in range(1, len(pattern)):
        while i and pattern[i] != pattern[j]:
            i = failure[i - 1]
        i += int(pattern[i] == pattern[j])
        failure[j] = i
    i = count = 0
    for token in _tokens(result):
        while i and pattern[i] != token:
            i = failure[i - 1]
        i += int(pattern[i] == token)
        if i == len(pattern):
            count += 1
            i = failure[i - 1]
    return count


def _selectors(code):
    paths = set()
    pending = [code]
    while pending:
        op, *args = pending.pop()
        if op == "q":
            _require(len(args) == 1, "invalid quote")
            continue
        if op == "s":
            path, = args
            _require(all(type(i) is int and i in (0, 1) for i in path),
                     "invalid selector")
            paths.add(tuple(path))
        else:
            _require((op == "l" and len(args) == 1) or (op == "a" and len(args) == 2),
                     "invalid constructor")
            pending.extend(args)
    proper = paths - {()}
    fork = any(a[:len(b)] != b and b[:len(a)] != a for a, b in combinations(proper, 2))
    return dict(selectors=len(paths), whole=() in paths, proper=len(proper), incomparable=fork)


def _link(event, procedures, shapes):
    f, x = event["pair"]
    y = event["answer"]
    _require(event["direct"] and event["fresh"] and event["status"] == "ANSWER"
             and event["kind"] == "DIRECT" and 2 <= f < y and 0 <= x < y < len(shapes)
             and f != x, "invalid chain receipt")
    a = event["assembly"]
    _require(a and a[0] == "available" and a[1] == event["returned"] is not None,
             "unconfirmed chain forecast")
    model = procedures[str(f)]["learner"]
    _require(model is not None, "missing active program")
    data = json.dumps([model["code"], model["guard"]], sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    signature = sha256(data.encode("ascii")).hexdigest()
    _require(signature == event["program"]["signature"], "active signature mismatch")
    syntax = _selectors(model["code"])
    n = _occurrences(shapes[x], shapes[y])
    _require(syntax["selectors"] and (n or (not syntax["whole"] and syntax["proper"])),
             "incompatible selector and observed tree")
    return dict(at=list(event["at"]), row=event["row"], pair=[f, x], answer=y,
                signature=signature, occurrences=n, **syntax)


def _later(children, second, shapes):
    # Keep actual uses, even when nonfresh or containing the complete operand.
    # No prediction, live program, or forecast evidence is required here.
    z = second["answer"]
    prev = second["at"]
    row = second["row"]
    uses = []
    for child in children:
        at = child["at"]
        pair = child["pair"]
        out = child["answer"]
        _require(at[:2] > second["at"][:2] and at > prev and child["row"] > row
                 and child["direct"] and child["kind"] == "DIRECT"
                 and child["status"] == "ANSWER" and z in pair and 0 <= out < len(shapes),
                 "invalid later use")
        prev, row = at, child["row"]
        roles = [side for side, v in zip(("left", "right"), pair, strict=True) if v == z]
        n = _occurrences(shapes[z], shapes[out])
        fresh = child["fresh"]
        if fresh:
            _require(out > max(pair) and len(roles) == 1, "invalid fresh use")
        uses.append(dict(at=list(at), row=row, pair=list(pair), answer=out, roles=roles,
                         fresh=fresh, occurrences=n, extension=fresh and n == 0))
    return uses


def _group():
    keys = ["n", "declared_new", "c_absent", "both_absent", "immediate", *_ENDPOINTS,
            "contrast_no_vote", "contrast_partial", "contrast_all_missed",
            "extension_left", "extension_right", "extension_both"]
    for role in ("primary", "secondary"):
        keys.extend(role + "_" + kind for kind in ("zero", "one", "multiple", "whole_selector"))
    for width in _WIDTHS:
        keys.extend(k + "_w" + str(width) for k in ("n", "immediate", "transform"))
    for k in ("immediate", *_ENDPOINTS):
        keys.extend((k + "_c_absent", k + "_both_absent"))
    for name in _CONTROLS:
        keys.extend(name + "_" + vote for vote in ("hit", "miss", "abstain"))
    return dict.fromkeys(keys, 0)


def audit_texture(register, shapes, cuts):
    """A-only endpoints, with separate A and C assignment denominators."""
    groups = {lot: _group() for lot in ("A", "C")}
    distinct = {lot: {role + "_" + key: set()
                      for role in ("primary", "secondary", "transform")
                      for key in ("heads", "signatures")} for lot in groups}
    records = []
    previous = None
    for entry in register["episodes"]:
        lot = entry["lot"]
        if lot not in groups:
            continue
        slot = entry["slot"]
        t, ep = slot
        width = entry["width"]
        _require(entry["chosen"] == lot and width in _WIDTHS and
                 (previous is None or previous < slot), "invalid assignment order")
        previous = slot
        options = entry["options"]
        target = options[lot]
        declared = target["candidate"]
        c_absent = options["C"]["candidate"]
        both = options["A"]["candidate"] and c_absent
        group = groups[lot]
        w = "_w" + str(width)
        group["n"] += 1
        group["n" + w] += 1
        group["declared_new"] += int(declared)
        group["c_absent"] += int(c_absent)
        group["both_absent"] += int(both)
        if not entry.get("immediate"):
            continue

        cut = entry["cut"]
        source, actual = entry["source_event"], entry["measurement"]
        procedures = cuts[cut]["procedures"]
        first = _link(source, procedures, shapes)
        second = _link(actual, procedures, shapes)
        f, y = first["pair"][0], first["answer"]
        _require(entry["applied"] and entry["contact"] and entry["hit"]
                 and cut == (t - 1) // 4 * 4 and first["at"][:2] == [t, ep - 1]
                 and second["at"] == [t, ep, width + 1] and first["row"] < second["row"]
                 and first["pair"] == entry["source_pair"]
                 and entry["source"] == [ep - 1, first["at"][2], first["row"],
                                         source["receipt"][-1], f, y]
                 and target["f"] != f and second["pair"] == entry["root"] == [target["f"], y]
                 and second["signature"] == target["program"], "discontinuous carry chain")

        transform = second["occurrences"] == 0
        voted, correct = set(entry["voted"]), set(entry["correct"])
        _require(correct <= voted <= set(_CONTROLS), "invalid control votes")
        controls = {k: "hit" if k in correct else "miss" if k in voted else "abstain"
                    for k in _CONTROLS}
        later = _later(entry["later"], second, shapes) if transform else []
        sides = {side for use in later if use["extension"] for side in use["roles"]}
        flags = dict(transform=transform, double=transform and first["occurrences"] == 0,
                     fork=transform and second["incomparable"],
                     contrast=transform and not correct, extension=bool(sides))
        records.append(dict(slot=list(slot), cut=cut, lot=lot, width=width,
                            declared_new=declared, c_absent=c_absent, both_absent=both,
                            primary=first, secondary=second, controls=controls, later=later, **flags))

        for key, yes in (("immediate", True), *flags.items()):
            group[key] += int(yes)
            group[key + "_c_absent"] += int(yes and c_absent)
            group[key + "_both_absent"] += int(yes and both)
        group["immediate" + w] += 1
        group["transform" + w] += int(transform)
        for role, link in (("primary", first), ("secondary", second)):
            category = ("zero", "one", "multiple")[min(2, link["occurrences"])]
            group[role + "_" + category] += 1
            group[role + "_whole_selector"] += int(link["whole"])
            distinct[lot][role + "_heads"].add(link["pair"][0])
            distinct[lot][role + "_signatures"].add(link["signature"])
        if transform:
            distinct[lot]["transform_heads"].add(second["pair"][0])
            distinct[lot]["transform_signatures"].add(second["signature"])
            for name, role in controls.items():
                group[name + "_" + role] += 1
            if flags["contrast"]:
                suffix = "no_vote" if not voted else "all_missed" if len(voted) == 3 else "partial"
                group["contrast_" + suffix] += 1
            group["extension_left"] += int("left" in sides)
            group["extension_right"] += int("right" in sides)
            group["extension_both"] += int(len(sides) == 2)

    for lot, group in groups.items():
        group.update({"distinct_" + k: len(v) for k, v in distinct[lot].items()})
        for key in ("n", "immediate", "declared_new"):
            _require(group[key] == register["counts"][key + "_" + lot],
                     "denominator mismatch")
    return dict(counts={k: groups["A"][k] for k in _ENDPOINTS}, groups=groups, records=records)
