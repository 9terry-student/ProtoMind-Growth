"""Restore trained numeric state across devices without shared Adam tensors."""
from copy import deepcopy

from track_b_v02.models import portable_state


def restore_portable(model, checkpoint):
    # Optimizer.load_state_dict can retain CPU tensors, including Adam's step
    # counter. Each model must own the state it will mutate during continuation.
    model.restore(deepcopy(portable_state(checkpoint)))
