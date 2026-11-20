"""Whitelisted public I/O adapter for the existing Origin World."""
import json
from hashlib import sha256
import sys
from time import process_time_ns

sys.path.insert(0, "/deps")
sys.path.insert(0, "/code")
import numpy
from origin_world import World

def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()



def state(world):
    return {"state_sha256": digest([world.state.tolist(), world.mode, world.tick]),
            "rng_sha256": digest(world.rng.bit_generator.state)}


def main():
    if numpy.__version__ != "2.4.4":
        raise RuntimeError("Origin fixture requires the preserved NumPy 2.4.4 runtime")
    world = None
    paired = {}
    for line in sys.stdin:
        packet = json.loads(line)
        cmd = packet["command"]
        if cmd == "reset":
            world = World(packet["kind"], packet["fixture_seed"])
            obs = world.reset().tolist()
            result = {"observation": obs, **state(world)}
        elif cmd == "clone":
            paired[packet["name"]] = world.clone()
            result = state(world)
        elif cmd == "restore":
            world = paired[packet["name"]].clone()
            result = state(world)
        elif cmd == "step":
            result = world.step(packet["action"]).tolist()
        elif cmd == "probe":
            result = world.clone().step(packet["action"]).tolist()
        else:
            raise ValueError("unknown Origin command")
        print(json.dumps({"result": result, "cpu_ns": process_time_ns()}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
