"""Evaluator-side E0 Origin state and RNG recorder."""
import json
import sys
from time import process_time_ns

sys.path[:0] = ["/deps", "/code"]
import numpy as np
from origin_world import World


def snapshot(world, observation):
    return {
        "observation": observation.tolist(),
        "state": world.state.tolist(),
        "mode": world.mode,
        "tick": world.tick,
        "rng": world.rng.bit_generator.state,
    }


def main():
    if np.__version__ != "2.4.4":
        raise RuntimeError("Phase 3 requires the preserved NumPy 2.4.4 runtime")
    world = None
    for line in sys.stdin:
        request = json.loads(line)
        if set(request) == {"command", "seed"} and request["command"] == "reset":
            world = World("E0", request["seed"])
            observation = world.reset()
        elif set(request) == {"command", "action"} and request["command"] == "step":
            observation = world.step(request["action"])
        else:
            raise ValueError("invalid E0 world request")
        response = {"result": snapshot(world, observation), "cpu_ns": process_time_ns()}
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
