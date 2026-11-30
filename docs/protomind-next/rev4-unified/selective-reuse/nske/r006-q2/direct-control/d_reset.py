"""Boundary-aware support fit using the frozen Rev4 solvers and query code."""
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
import inspect
import textwrap
from types import FunctionType, MethodType

import torch


def segmented_encode(encode, lengths):
    def run(gru, x):
        return torch.cat([encode(gru, episode) for episode in x.split(lengths, dim=1)], dim=1)
    return run


def segmented_filter(log_filter, lengths):
    def run(log_t, emission, open_loop=False, smooth=False):
        pieces = [log_filter(t, e, open_loop=open_loop, smooth=smooth)
                  for t, e in zip(log_t.split(lengths, dim=-3), emission.split(lengths, dim=-3))]
        score, prior, xi = zip(*pieces)
        return (torch.cat(score, dim=-1), torch.cat(prior, dim=-2),
                torch.cat(xi, dim=-3) if smooth else None)
    return run


@lru_cache(maxsize=None)
def alternate_grid_template(adapt):
    """Make the single anchor expression replaceable, retaining the frozen fit."""
    before = "idx=torch.arange(M,device=h.device)*T//M"
    source = textwrap.dedent(inspect.getsource(adapt))
    if source.count(before) != 1:
        raise ValueError("frozen K1 compiler anchor expression changed")
    return compile(source.replace(before, "idx=_anchors(M,h.device)", 1), inspect.getfile(adapt), "exec")


def isolated(method, **overrides):
    return FunctionType(method.__code__, method.__globals__ | overrides, method.__name__,
                        method.__defaults__, method.__closure__)


@contextmanager
def replace_methods(*changes):
    prior = [(module, name, vars(module).get(name)) for module, name, _ in changes]
    try:
        for module, name, function in changes:
            setattr(module, name, MethodType(function, module))
        yield
    finally:
        for module, name, method in prior:
            if method is None:
                delattr(module, name)
            else:
                setattr(module, name, method)


def adaptation(model, support, lengths):
    if not lengths or min(lengths) < 1 or sum(lengths) != support.shape[1]:
        raise ValueError("support does not equal ordered episode lengths")
    if len(lengths) == 1:
        return model.adapt(support, None)
    adapt = model.k1.adapt.__func__
    fit = model.k2.fit.__func__
    k1 = isolated(adapt, encode=segmented_encode(adapt.__globals__["encode"], lengths))
    k2 = isolated(fit, log_filter=segmented_filter(fit.__globals__["log_filter"], lengths))
    with replace_methods((model.k1, "adapt", k1), (model.k2, "fit", k2)):
        return model.adapt(support, None)


def current_grid(model, support, lengths, bundle):
    """Change only the K1 compiler's anchors after the shared segmented evidence fit."""
    if lengths[-1] < 8:
        raise ValueError("current-episode diagnostic requires eight distinct anchors")
    adapt = model.k1.adapt.__func__

    def anchors(m, device):
        return sum(lengths[:-1]) + torch.arange(m, device=device) * lengths[-1] // m

    context = adapt.__globals__ | {
        "encode": segmented_encode(adapt.__globals__["encode"], lengths),
        "_anchors": anchors,
    }
    exec(alternate_grid_template(adapt), context)
    k1, diagnostics, _ = context["adapt"](model.k1, support, None)
    result = replace(bundle, parent=replace(bundle.parent, k1=k1))
    return result, diagnostics
