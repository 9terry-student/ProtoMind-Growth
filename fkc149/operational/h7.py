"""H7/1. No learner, lengths, predictions or clipped hashes reconstructed."""
import json

SLOTS = "LSEUXOG"
STATES = {"a": "absent", "o": "outside", "m": "missing", "b": "bound"}
CODE = {v:k for k,v in STATES.items()}
CUTS = (16, 20, 24, 28)

def check(ok):
    if not ok:
        raise ValueError("noncanonical H7/1 evidence")

def digest(s):
    check(type(s) is str and len(s) == 64 and set(s) <= set("0123456789abcdef"))
    return s

def cut(t):
    check(type(t) is int and t in CUTS)
    return t

def encode(note):
    check(type(note) is dict and set(note) == {"cut", "versions", "readings"})
    v = note["readings"]
    check(type(v) is dict and set(v) == set(SLOTS))
    symbols, values = "", []
    for label in SLOTS:
        entry = v[label]
        check(type(entry) is list and len(entry) == 3)
        state, word, new = entry
        check(type(state) is str and type(new) is bool)
        if state == "available":
            symbols += "n" if new else "v"
            values.append(digest(word))
        else:
            check(state in CODE and word is None and new is False)
            symbols += CODE[state]
    return [cut(note["cut"]), digest(note["versions"]), symbols] + values

def decode(w):
    check(type(w) is list and 3 <= len(w) <= 10)
    t, version, symbols = w[:3]
    check(type(symbols) is str and len(symbols) == 7)
    v = {}
    n = 3
    for label, code in zip(SLOTS, symbols, strict=True):
        if code in "vn":
            check(n < len(w))
            v[label] = ["available", digest(w[n]), code == "n"]
            n += 1
        else:
            check(code in STATES)
            v[label] = [STATES[code], None, False]
    check(n == len(w))
    return {"cut": cut(t), "versions": digest(version), "readings": v}

def wire(x):
    return json.dumps(x, ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("ascii")

def commit(note):
    compressed = encode(note)
    full = wire(note)
    check(wire(decode(compressed)) == full)
    check(100 * len(wire(compressed)) <= 76 * len(full))
    return compressed

def restore(w):
    out = decode(w)
    check(wire(encode(out)) == wire(w))
    return out
