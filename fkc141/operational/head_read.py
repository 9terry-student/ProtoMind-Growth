"""Commit seven independent readings of one selected, unobserved call."""

from .forward import project
from .formation import checksum, exact


def commit(block, f, x, current, previous, read, bounded, digest, known, cost):
    if type(f) is not int or f < 2 or f == x:
        return None

    left, right = read(f), read(x)
    case = current.get(f) or {}
    learner = case.get("learner")
    unmasked = dict(learner, guard=None) if learner is not None else None
    old = (previous.get(f) or {}).get("learner")
    slots = (("L", learner), ("S", case.get("single")), ("E", case.get("early")),
             ("U", case.get("unguarded")), ("X", unmasked), ("O", old), ("G", block["G"]))

    versions, readings = {}, {}
    for label, program in slots:
        operand = (left, right) if label == "G" else right
        state, word = project(program, operand, bounded, cost, "head_" + label)
        exact(state in ("absent", "outside", "missing", "bound", "available")
              and (state == "absent") == (program is None)
              and (state != "outside" or bool(program.get("guard")))
              and (state == "available") == (word is not None),
              "invalid head reading " + label)
        versions[label] = checksum([program["code"], program.get("guard")]) if program else None
        readings[label] = [state, digest(word) if word is not None else None,
                           bool(word is not None and word not in known)]

    return dict(cut=block["cut"], versions=checksum(versions), readings=readings)
