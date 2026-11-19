"""E0 pilot Executor. Simulator state and clone handles stay in this process."""
from .e0_inquiry_runtime import (
    ACTIONS, ARMS, OBS, budget, checkpoint_hashes, cli, draw, fixed_question, world_for,
)


def collect(world, worker, journal, seed, phase, count, spec, start, arm="E"):
    for index in range(count):
        if index % spec["reset_every"] == 0:
            obs = world.reset().tolist()
            journal.record("reset", {"index": index, "phase": phase, "arm": arm, "observation": obs})
        if phase == "warmup":
            action_draw = (index + draw(seed, f"warmup:{index//ACTIONS}", ACTIONS)) % ACTIONS
        else:
            action_draw = draw(seed, f"action:{index}", ACTIONS)
        step = index + (spec["warm_steps"] if phase == "intervene" else 0)
        before = worker.send("decide", obs=obs, step=step, policy=arm, draw=action_draw,
                             external=fixed_question() if arm == "D" else None)
        journal.record("decision", before)
        obs = world.step(before["action"]).tolist()
        after = worker.send("observe", obs=obs)
        journal.record("outcome", after)
        budget(worker, start, spec)


def evaluate(world, worker, journal, seed, spec, arm):
    for index in range(spec["evaluation_steps"]):
        if index % spec["reset_every"] == 0:
            obs = world.reset().tolist()
            journal.record("reset", {"index": index, "phase": "evaluate", "arm": arm, "observation": obs})
        action = (index + draw(seed, "evaluation-offset", ACTIONS)) % ACTIONS
        prediction = worker.send("predict", obs=obs)
        journal.record("evaluation_prediction", {"index": index, "input": obs, "action": action, **prediction})
        obs = world.step(action).tolist()
        journal.record("evaluation_outcome", {"index": index, "observation": obs})


def execute(seed, worker, spec, journal, start):
    world = world_for(seed)
    worker.send("init", width=OBS, actions=ACTIONS)
    collect(world, worker, journal, seed, "warmup", spec["warm_steps"], spec, start)
    common = worker.send("checkpoint")
    journal.record("common_checkpoint", common)
    for arm in ARMS:
        state = worker.send("restore", checkpoint=common)
        journal.record("restore", {"arm": arm, **checkpoint_hashes(state)})
        collect(world.clone(), worker, journal, seed, "intervene", spec["intervention_steps"], spec, start, arm)
        final = worker.send("checkpoint")
        journal.record("final_checkpoint", {"arm": arm, "checkpoint": final})
        evaluate(world.clone(), worker, journal, seed, spec, arm)
        if worker.send("checkpoint") != final:
            raise RuntimeError("evaluation modified frozen Core state")
    return {"arms": list(ARMS), "steps_per_arm": spec["warm_steps"] + spec["intervention_steps"] + spec["evaluation_steps"]}


if __name__ == "__main__":
    cli("executor", execute)
