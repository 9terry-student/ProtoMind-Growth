"""Direct primitive-computation control, run after freezing learner artifacts."""
import argparse
from pathlib import Path

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc015.closure import native_closure

from .learner import measure
from .source import WORLD


def direct(output):
    k, prims = make_prims(WORLD)
    samples = []
    archived = None
    for _ in range(5):
        times = {}
        raw = {str(n): measure(times, str(n), lambda: native_closure(k, prims, n, 1200))
               for n in (3, 4)}
        if not all(row["stable"] for row in raw.values()):
            raise ValueError("Direct closure exceeded its ceiling")
        if archived is None:
            archived = raw
        elif archived != raw:
            raise ValueError("Direct closure changed")
        samples.append(times)
    dump(output/"direct.json", {"closure": archived, "samples": samples})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    direct(parser.parse_args().output)
