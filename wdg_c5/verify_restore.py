
"""Restore a frozen cold-start result in new learner processes and verify behavior."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from wdg01a.common import check, digest, encode
from wdg_c2.run_successor import extract, rejected
from wdg_c5.run import HERE, NATIVE, WORLD, boundary, learner, read


def main():
    cfg = read(HERE / "design.json")
    root = cfg["roots"][0]["root"]
    folder = Path.home() / f".local/state/wdg-c5-main-primary-v1/{root}"
    original = read(folder / "result.json")
    check(original["status"] == "COMPLETED", "selected restoration source did not complete")
    locks = [e["payload"]["lock"]["prediction"]["predictions"]
             for e in original["journal"] if e["kind"] == "LOCK"]
    probe = next(p for p in locks if p.get("sample_checkpoint") == 36 and "GROWTH_FULL" in p["forecasts"])
    objective = next(p for p in locks if "public_objective" in p)
    verified = []
    with TemporaryDirectory() as tmp:
        t = Path(tmp)
        n, v = t / "native", t / "private_eval"
        extract(cfg["source"], NATIVE, n)
        extract(cfg["source"], WORLD, v)
        sys.path.insert(0, str(v))
        from p18_wdg02_h007.world import World
        from numpy import argmax
        world = World(root, cfg["roots"][0]["family"], "C", cfg["budget"])
        prior = t / "bounds.json"
        prior.write_bytes(encode(read(v / WORLD[-1])["growth_bounds"]))
        previous = folder / "state/final.pkl"
        for label in ("first", "second"):
            with learner(n, prior, t / label, previous=previous) as (call, cost):
                b = boundary(call)
                corrupt = rejected(lambda: call("restore", sha="0" * 64), "checkpoint SHA mismatch")
                state = call("restore", sha=original["checkpoint"]["sha256"])
                check(state == original["final"], "restored state differs from sealed original")
                f = call("forecast", xs=probe["input"])
                check(f == probe["forecasts"], "restored holdout forecast mismatch")
                f_goal = call("forecast", xs=[objective["observation"]])["GROWTH_FULL"][0]
                action = int(argmax([world.goal_reward(p, objective["objective_index"]) for p in f_goal]))
                check(f_goal == objective["forecast"] and action == objective["choice"], "restored goal action differs")
                query = call("question", xs=probe["input"][:4])
                row = original["target"][-1]
                next_state = call("observe", row=row["row"], next_x=row["next_x"])
                verified.append((state, query, next_state))
    check(verified[0] == verified[1], "restored update differs by process")
    print(json.dumps({"root": root, "checkpoint": original["checkpoint"], "bad_sha_rejected": corrupt,
                      "fork_count": len(verified), "state_exact": True,"holdout_forecasts_exact": True,
                      "sealed_policy_action_exact": True, "next_query_exact": True,
                      "next_update_exact": True, "after_next_update_sha256": digest(verified[0][2])},
                     indent=2))


if __name__ == "__main__":
    main()
