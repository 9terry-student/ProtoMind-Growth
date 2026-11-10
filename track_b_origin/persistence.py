"""Trace and atomic checkpoints for a trusted single-writer run directory."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def encode(value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)
    return json.dumps(value, default=convert, allow_nan=False, separators=(",", ":"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(encode(value)+"\n", encoding="utf-8")
    temporary.replace(path)


class Journal:
    def __init__(self, path, run, restored=None, enabled=True):
        self.run = run
        self.step = 0
        self.enabled = enabled
        self.count = 0
        self.seconds = 0.
        self.file = path.open("r+b" if restored else "xb")
        if restored:
            self.count, offset, self.seconds = restored
            if self.file.seek(0, os.SEEK_END) < offset:
                self.file.close()
                raise ValueError("Journal is shorter than checkpoint")
            self.file.seek(offset)
            self.file.truncate()

    def emit(self, event, experience_id=None, cell_id=None, before=None, after=None, evidence=None):
        if not self.enabled:
            return
        start = perf_counter()
        self.count += 1
        row = dict(event_id=f"{self.run}/{self.count:08d}", event=event, step=self.step,
                   experience_id=experience_id, cell_id=cell_id, before=before, after=after, evidence=evidence)
        self.file.write((encode(row)+"\n").encode("utf-8"))
        self.seconds += perf_counter()-start

    def state(self):
        self.file.flush()
        os.fsync(self.file.fileno())
        return self.count, self.file.tell(), self.seconds


def save_checkpoint(path, state, device):
    target = path.with_suffix(".tmp")
    payload = dict(schema=1, state=state, device=str(device), cpu_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None)
    with target.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    target.replace(path)


def load_checkpoint(path, device):
    # This file contains trusted Python state. Never load arbitrary third-party checkpoints.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["schema"] != 1:
        raise ValueError("Unsupported checkpoint schema")
    saved_cuda = payload["device"].startswith("cuda")
    if saved_cuda != str(device).startswith("cuda"):
        raise ValueError("Exact continuation requires the same device type")
    torch.set_rng_state(payload["cpu_rng"].cpu())
    if saved_cuda:
        torch.cuda.set_rng_state(payload["cuda_rng"].cpu(), device)
    return payload["state"]

