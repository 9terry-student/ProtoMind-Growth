"""EXPLORATORY D-X: refinement vs falsification. Linear S3 + y2 worlds (roots 990801-990830, the d1 roots): function-level
relaxation selection (registered rule) and the tension-gated rule lcn1.funcs.relaxation_tension (a CV-preferred
relaxation is a falsification only if the relaxed parameter departs from the cell beyond the cell's own uncertainty)."""
import numpy as np
from worlds_g1 import G1World, M_S
from lcn0.kcjepa import ar1, kc_direction
from lcn1 import funcs as FC


def run(job):
    root = job["root"]; W = G1World(root)
    OA, AA, SA, YA, _ = W.collect2(2, 1, 0, instrumented=True, nonlinear=False); x = OA[:, :, 0]; p_core, Jp = ar1(x); F1 = FC.fit_function_cell(x, YA); q, Jq = F1["q"], F1["J"]
    OU, AU, SU, YU, _ = W.collect2(16, 2, 0, nonlinear=False); OL, AL, SL, YL, Y2L = W.collect2(4, 2, 2, nonlinear=False)
    out = dict(id=job["id"], root=root, p_core=p_core, Jp=Jp, q=q, Jq=Jq, p1=float(W.poles[1]), pk=W.pk, res={})
    for arm, (p, qq) in dict(core=(p_core, q), wrong_state=(float(W.poles[2]), q), wrong_func=(p_core, float(np.clip(q - 0.3, 0.2, 0.95)))).items():
        w = kc_direction(OU, AU, M_S, p)[0]
        for ny in (1, 2, 4):
            r = FC.relaxation_select(OL[:ny] @ w, OL[:ny], OU, AU, M_S, YL[:ny], qq); t = FC.relaxation_tension(r, p, Jp, qq, Jq)
            out["res"][f"{arm}/n{ny}"] = dict(cv_fired=r["fired"], choice=r["choice"], **t)
    return out


def jobs():
    return [dict(id=f"dx_{r}", root=r, cap_s=300) for r in range(990801, 990831)]
