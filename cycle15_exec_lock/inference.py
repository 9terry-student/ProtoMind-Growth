"""Stateless Core inference. The scorer owns all labels and schedules."""
from math import fsum


def predict(model, x):
    scope = model["scope"]
    state = model["fallback"] if scope is not None and (x[2] > scope["boundary"]) != scope["upper"] else model["state"]
    a, b, c = state["weights"]
    a_out = fsum(w * v for w, v in zip(a, (1, x[0], x[3]), strict=True))
    c_out = fsum(w * v for w, v in zip(c, (1, x[2], x[3]), strict=True))
    b_out = b[0] + b[1] * x[1]
    if state["parent"] != -1:
        b_out += b[2] * (a_out if state["parent"] == 0 else c_out)
    return a_out, b_out, c_out
