"""R10-E4 (exploratory extension, design log D10-10, added after E interim showed no transfer effect at 16 episodes):
the same chains / worlds / arms as exp_e, but 4 training episodes per life, where a life can rarely learn a latent itself.
Arms: carry, fresh, human (rand and carry_exact omitted to bound cost)."""
import exp_e as E
E.NE = 4
run = E.run


def jobs():
    return [dict(id=f"e4_{arm}_{c}", chain=c, arm=arm, cap_s=900) for c in range(5) for arm in ("carry", "fresh", "human")]
