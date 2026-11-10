"""Crossed gate and independent review-time audit."""
from dataclasses import replace

from .lifecycle import assess, reasons
from .worlds import collect, subset


def audit_label(stats, gate, retirement=False):
    near = stats["near"]
    if near["support"] < gate.min_local_rows:
        return "unresolved"
    why = reasons(stats, gate, retirement=retirement)
    return "harm" if why else "useful"


def crossed(kind, variant, seed, prefix, model, bank, candidate, gate, reserved):
    """Freeze the candidate and backbone while varying policy, robustness, rows and gate."""
    before = list(bank.live.values())
    evidence = {}
    result = []
    for policy in ("random", "self", "active"):
        # Equal reset and RNG seed for each collector. Support is measured on the
        # resulting stream, since action choices change subsequent observations.
        roles = {}
        for i, (role, regime) in enumerate((("near", variant), ("same", variant),
                                           ("shifted", 1-variant), ("past", 0))):
            name = f"{prefix}/{policy}/{role}"
            roles[role] = collect(kind, regime, seed+i, name, 2, policy, model, bank, candidate.children[0])
            evidence[name] = roles[role]
        for distribution in ("same", "shifted"):
            for size in (16, 32, 64):
                splits = {r: subset(roles[k], range(size)) for r, k in
                          (("near", "near"), ("robust", distribution), ("past", "past"))}
                stats = assess(model, bank, splits, before, candidate, reserved)
                for name, threshold in (("registered", gate), ("strict", replace(
                        gate, min_local_rows=8, min_improvement=.07, max_regression=.0075))):
                    why = reasons(stats, threshold)
                    result.append(dict(policy=policy, distribution=distribution, rows_per_split=size,
                                       gate=name, accepted=not why, reasons=why, stats=stats))
    return result, evidence


def independent(kind, variant, seed, prefix, model, bank, candidate, gate):
    before = list(bank.live.values())
    splits = {role: collect(kind, regime, seed+i, f"{prefix}/{role}", 8) for i, (role, regime) in
              enumerate((("near", variant), ("robust", 1-variant), ("past", 0)))}
    stats = assess(model, bank, splits, before, candidate)
    return dict(label=audit_label(stats, gate, candidate.operation == "RETIRE"), stats=stats), splits

