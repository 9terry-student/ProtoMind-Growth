"""Summarize logged concept proposals and admissions in FKC-004 E1."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT, dump, manifest, read_verified


def audit():
    path = ROOT / "fkc004/results/e1_learner_raw.zip"
    read_verified(path, manifest(path.parent / "SHA256SUMS")[path.name])
    counts = defaultdict(Counter)
    class_sizes = defaultdict(list)
    with ZipFile(path) as archive:
        names = [x for x in archive.namelist() if x.endswith(("_s0.json", "_s1.json", "_s2.json"))]
        for name in names:
            row = json.loads(archive.read(name))
            w = row["world"]
            for arm in row["arms"].values():
                before, after = arm["bootstrap"], arm["final"]
                counts[w].update(arms=1, callbacks=sum("concept" in event for event in arm["log"]),
                                 installs=len(after["concepts"]) - len(before["concepts"]),
                                 cap_starts=int(len(before["concepts"]) >= 8),
                                 semantic_rejects=sum(n for key, n in arm["summary"]["stats"].items()
                                                      if key.startswith("concept_reject_")))
                class_sizes[w].append(after["levels"]["5"]["classes"])
    return {w: dict(rows, final_class_range=[min(class_sizes[w]), max(class_sizes[w])])
            for w, rows in counts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    dump(parser.parse_args().out, audit())
