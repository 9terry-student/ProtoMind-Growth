"""Typed, private-state native bridge. The evaluator loads no Core package."""
import hashlib
import pickle

from wdg01a.common import digest


def pack_state(core, rng):
    data = pickle.dumps((core, rng), protocol=5)
    return data, hashlib.sha256(data).hexdigest()


def unpack_state(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("checkpoint digest mismatch")
    # This accepts only bytes serialized inside this learner process.
    return pickle.loads(data)


OPERATIONS = {
    "p18": {"enter_source", "learn_source", "integrate", "start_target",
            "choose_question", "predict", "learn_target", "routing_status", "export"},
    "tb": {"forecast", "intent", "prepare_probe", "observe", "observe_stop"},
}


class SuccessorAdapter:
    def __init__(self, track, prior, **settings):
        self.track = track
        if track == "p18":
            import numpy as np
            from p18_wdg01_h006.core import Core
            self.core = Core(settings["seed"], "wdg-c2", prior["bounds"])
            self.rng = np.random.default_rng(settings["query_rng"])
        elif track == "tb":
            from inquiry_005.core_worker import Inquiry
            self.core = Inquiry(settings["arm"], prior)
            self.rng = None
        else:
            raise ValueError("unsupported Core track")
        self.checkpoint = None

    def invoke(self, name, fields):
        if name not in OPERATIONS[self.track]:
            raise ValueError("unsupported native operation")
        if name == "choose_question":
            selection, local, old, variance, score = self.core.question(
                fields["xs"], self.rng, True)
            return {"selection": selection, "local": local.tolist(), "previous": old.tolist(),
                    "variance": variance.tolist(), "scores": score.tolist()}
        value = getattr(self.core, name)(**fields)
        if name == "export":
            value.pop("runtime_token", None)
        return value.tolist() if hasattr(value, "tolist") else value

    def snapshot(self):
        self.checkpoint = pack_state(self.core, self.rng)
        data, sha = self.checkpoint
        try:
            unpack_state(data+b"corrupted", sha)
        except ValueError:
            return {"sha256": sha, "bytes": len(data), "corruption_rejected": True}
        raise ValueError("corrupt checkpoint accepted")

    def restore(self):
        self.core, self.rng = unpack_state(*self.checkpoint)
        return {"mode": "ADAPTER_FULL_STATE_RESTORE"}

    def state(self):
        if self.track == "p18":
            record = self.core.export()
            record.pop("runtime_token", None)
            return {"revision": sum(len(x) for x in self.core.rows.values()),
                    "hash": digest(record),
                    "rng": digest(self.rng.bit_generator.state),
                    "events": digest(self.core.events)}
        return {"revision": self.core.total, "cell_counts": self.core.learner.storage(),
                "offset": self.core.offset, "rng": digest(self.core.rng.getstate())}
