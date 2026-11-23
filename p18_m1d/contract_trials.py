"""Materialize development mechanism checks and raw sequential probes."""
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

from p18_m1a.development import write

from .atomic import AtomicProvider
from .continuous import run as continuous
from .safety_trials import DirectionWorld, PIN, SECOND, Event, Thread, lease_for, mechanisms, old_pairs


def concurrent_remap():
    entered = Event()
    requested = Event()
    outcomes = []

    class BlockingWorld(DirectionWorld):
        def step(self, action):
            entered.set()
            if not requested.wait(2):
                raise RuntimeError("remap contender did not enter")
            return super().step(action)

    provider = AtomicProvider(BlockingWorld())
    provider.replace_live_revisions((PIN, SECOND))
    stamp = provider.observe()
    lease = lease_for(provider, stamp)

    def contender():
        if entered.wait(2):
            requested.set()
            provider.replace_interface(DirectionWorld(inversion=True))
            outcomes.append("REMAPPED")

    remap = Thread(target=contender)
    remap.start()
    post = provider.dispatch(lease, 0)
    remap.join(3)
    assert outcomes == ["REMAPPED"] and post == (0.0, 0.4)
    assert [event["event"] for event in provider.events] == ["ATOMIC_ACTION", "INTERFACE_REPLACED"]
    assert provider.events[0]["epoch"] == provider.events[1]["before"]
    return {"case": "CONCURRENT_REMAP_SERIALIZED", "post": post, "events": provider.events}


def main():
    out = Path("dev-out/safety-final")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "mechanisms.json", mechanisms() + [concurrent_remap()])
    write(out / "historical.json.gz", old_pairs(Path("dev-out/forensics/audit.json.gz")))
    write(out / "continuous.json.gz", [continuous(18525000+i, i%2 == 0) for i in range(4)])


if __name__ == "__main__":
    main()
