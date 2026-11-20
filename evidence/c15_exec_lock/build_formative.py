"""Recreate public historical fixture packets using only the previously published roster."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import random
import sys

from cycle15_followup_b import development as historical
from cycle15_exec_lock.wire import checkpoint_bytes

SOURCE = Path("evidence/c15_followup_b/development")
SEGMENTS = {"old": "recent", "validation": "validation", "archive": "archive", "current": "current"}


def load(path):
    return json.loads(path.read_bytes())


def fixture_set():
    roster = load(SOURCE / "RESULTS.json")["worlds"]
    expected = {f"t2-scope-compose-dev-01/{family}/{i}" for family in historical.FAMILIES for i in range(3)}
    if set(roster) != expected:
        raise ValueError("historical development fixture roster differs")
    fixtures = {}
    for world in sorted(roster):
        _, family, i = world.split("/")
        world_id, initial, public, queries = historical.make_fixture(family, int(i))
        source = SOURCE / world.replace("/", "_")
        if world_id != world or queries != load(source / "queries.json"):
            raise ValueError("historical query replay mismatch")
        public = {SEGMENTS[name]: values for name, values in public.items()}
        public.update({"reference": initial["pre"], "graph-gate": initial["graph_validation"]})
        observed = {segment: [{"id": f"{segment}/{j:03d}", "X": x, "observed": y}
                              for j, (_, x, y) in enumerate(values)] for segment, values in public.items()}
        private = [{"id": f"query/{j:03d}", "X": x, "truth": y, "regime": new, "counterfactual": y}
                   for j, (new, (_, x, y)) in enumerate(
                       (group == "current", row) for group in ("prior", "current") for row in queries[group])]
        fixed_route_rng = random.Random(sha256(f"t2-causal-placebo-dev-01/{world}".encode()).digest())
        originals = {}
        for arm in historical.ARMS:
            data = load(source / f"{arm}.json")
            originals[arm] = {phase: sha256(checkpoint_bytes(data[phase])).hexdigest() for phase in ("pre", "post")}
        fixtures[world] = {"packet": {"observations": observed, "fixed_upper": bool(fixed_route_rng.getrandbits(1))},
                           "private": {"primary": private}, "original_checkpoint_sha256": originals,
                           "source_query_sha256": sha256((source / "queries.json").read_bytes()).hexdigest()}
    return fixtures


if __name__ == "__main__":
    raw = json.dumps(fixture_set(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    Path(sys.argv[1]).write_bytes(gzip.compress(raw, mtime=0))
