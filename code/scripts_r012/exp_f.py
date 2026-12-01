"""R12-F: active inquiry for representation formation. Can the Core choose experience that forms its representations
faster than fixed, uniform, diverse or yoked experience?

Roots 981501-981510 (PhysWorld12 universes). Parent life as in K (16 episodes) -> library. Child life (K child tasks: D.D,
R.D, K.R, latch with delayed press of action g). Episode 1 is collected under the habitual policy (action 0 with p 0.8);
episodes 2-4 under the arm's policy; then the Core forms on the 4 episodes; 16 test episodes under the uniform policy.
Arms
  know_adapt    Core-chosen policy per episode by EIG under its own world model (rkl2.inquiry), library = parent
  know_uniform  uniform sticky policy                     know_habit   habitual policy throughout
  know_cycle    bias1, bias2, uniform (diverse, not adaptive)
  know_yoked    the policy sequence that know_adapt chose in the PARTNER root (root+1 cyclic): same diversity, not tailored
  fresh_adapt / fresh_uniform   the same without prior knowledge
Metrics: test NMSE (y3..y6, geo), functional formation, chosen policies and their EIG scores, CPU."""
import time
import numpy as np
import budget12 as B
from common12 import code_hash, geo
from worlds12 import Universe, Life, task_set, formation
from rkl2.core2 import RKL2, Config2, Library, Ev
from rkl2.inquiry import POLICIES, choose_policy, sample_actions
from exp_k import parent

ROOTS = list(range(981501, 981511)); Y = (3, 4, 5, 6); M = 3; N_EP = 4
ARMS = ("know_adapt", "know_uniform", "know_habit", "know_cycle", "know_yoked", "fresh_adapt", "fresh_uniform")
CODE_FILES = ["rkl2/core2.py", "rkl2/kse.py", "rkl2/inquiry.py", "scripts_r012/exp_f.py", "scripts_r012/worlds12.py"]


def child(root):
    uni = Universe(root)
    return Life(uni, task_set("child", np.random.default_rng([root, 4])), root * 10 + 2)


def episode(C, k, pol):
    probs = POLICIES[pol]
    return C.collect(1, 10 + k, policy=lambda E, T, r: sample_actions(probs, E, T, r))


def life(root, plib, mode, seq=None):
    """mode: adapt | fixed sequence (list of policy names for episodes 2..N)."""
    C = child(root); Os, As = [], []; chosen = ["habit0"]; eigs = []
    O, A, _ = episode(C, 0, "habit0"); Os.append(O); As.append(A)
    rng = np.random.default_rng([root, 40])
    for k in range(1, N_EP):
        Oc, Ac = np.concatenate(Os), np.concatenate(As)
        if mode == "adapt":
            core = RKL2(7, M, Config2(targets=list(Y), check=B.check), plib.carried(1.0) if plib is not None else Library())
            core.form(Ev(Oc, Ac, M, core.lib)); pol, sc = choose_policy(core, Oc, Ac, rng); eigs.append(sc)
        else:
            pol = seq[k - 1]
        chosen.append(pol); O, A, _ = episode(C, k, pol); Os.append(O); As.append(A)
    Oc, Ac = np.concatenate(Os), np.concatenate(As)
    core = RKL2(7, M, Config2(targets=list(Y), check=B.check), plib.carried(1.0) if plib is not None else Library())
    core.form(Ev(Oc, Ac, M, core.lib))
    Ot, At, Zt = C.collect(16, 99, policy=lambda E, T, r: sample_actions(POLICIES["uniform"], E, T, r))
    nm = core.predict_nmse(Oc, Ac, Ot, At, Y); fm = formation(core, Ot, At, Zt)
    return dict(nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), formation=fm, policies=chosen, eig=eigs,
                presses=[int((a == g).sum()) for a in As for g in range(M)])


def run(job):
    root, arm = job["root"], job["arm"]; t0 = time.process_time()
    out = dict(id=job["id"], root=root, arm=arm, code_sha=code_hash(CODE_FILES))
    plib = None
    if arm.startswith("know"):
        _, plib, pinfo = parent(root); out["parent_nmse"] = pinfo["nmse_y_geo"]
    if arm.endswith("adapt"):
        r = life(root, plib, "adapt")
    elif arm.endswith("uniform"):
        r = life(root, plib, "fixed", ["uniform"] * (N_EP - 1))
    elif arm == "know_habit":
        r = life(root, plib, "fixed", ["habit0"] * (N_EP - 1))
    elif arm == "know_cycle":
        r = life(root, plib, "fixed", ["bias1", "bias2", "uniform"])
    elif arm == "know_yoked":
        partner = ROOTS[(ROOTS.index(root) + 1) % len(ROOTS)]
        _, pl2, _ = parent(partner)
        seq = life(partner, pl2, "adapt")["policies"][1:]
        r = life(root, plib, "fixed", seq); r["yoked_to"] = partner
    out.update(r); out["cpu_s"] = time.process_time() - t0
    out["provenance"] = dict(policy_choice="CORE_GENERATED (EIG under the Core's world model)", world="EVALUATOR (worlds12)", formation="EVALUATOR_ONLY")
    return out


def jobs():
    return [dict(id=f"f_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
