"""Blind replay implementation. Reads the preregistration and a fresh simulator only."""
from .e0_inquiry_runtime import (
    ACTIONS, ARMS, OBS, budget, checkpoint_hashes, cli, draw, fixed_question, world_for,
)


def review(seed, worker, spec, journal, start):
    initial_world = world_for(seed)
    checkpoint = worker.send("init", width=OBS, actions=ACTIONS)
    warm = spec["warm_steps"]
    reset_every = spec["reset_every"]
    steps = {"warmup": warm, "intervene": spec["intervention_steps"], "evaluate": spec["evaluation_steps"]}
    phases = [("warmup", "E")] + [(phase, arm) for arm in ARMS for phase in ("intervene", "evaluate")]
    for phase, arm in phases:
        if phase == "warmup":
            simulator = initial_world
        else:
            simulator = initial_world.clone()
        if phase == "intervene":
            restored = worker.send("restore", checkpoint=checkpoint)
            if restored != checkpoint:
                raise RuntimeError("non-identical checkpoint restoration")
            journal.record("restore", {"arm": arm, **checkpoint_hashes(restored)})
        for index in range(steps[phase]):
            if index % reset_every == 0:
                sensors = simulator.reset().tolist()
                journal.record("reset", {"index": index, "phase": phase, "arm": arm, "observation": sensors})
            if phase == "evaluate":
                action = (index + draw(seed, "evaluation-offset", ACTIONS)) % ACTIONS
                predictions = worker.send("predict", obs=sensors)
                journal.record("evaluation_prediction", {"index": index, "input": sensors, "action": action, **predictions})
                sensors = simulator.step(action).tolist()
                journal.record("evaluation_outcome", {"index": index, "observation": sensors})
            else:
                options = {
                    "obs": sensors, "step": index, "policy": arm,
                    "draw": (index + draw(seed, f"warmup:{index//ACTIONS}", ACTIONS)) % ACTIONS,
                    "external": None,
                }
                if phase == "intervene":
                    options.update(step=warm + index, draw=draw(seed, f"action:{index}", ACTIONS),
                                   external=fixed_question() if arm == "D" else None)
                before = worker.send("decide", **options)
                journal.record("decision", before)
                sensors = simulator.step(before["action"]).tolist()
                journal.record("outcome", worker.send("observe", obs=sensors))
            budget(worker, start, spec)
        if phase == "warmup":
            checkpoint = worker.send("checkpoint")
            journal.record("common_checkpoint", checkpoint)
        elif phase == "intervene":
            final = worker.send("checkpoint")
            journal.record("final_checkpoint", {"arm": arm, "checkpoint": final})
        elif worker.send("checkpoint") != final:
            raise RuntimeError("evaluation contaminated Core state")
    return {"arms": list(ARMS), "steps_per_arm": sum(steps.values())}


if __name__ == "__main__":
    cli("reviewer", review)
