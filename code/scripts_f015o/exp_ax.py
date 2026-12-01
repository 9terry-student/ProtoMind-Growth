"""EXPLORATORY A-X (HYPOTHESES_EXPLORATORY_F015O_X.json): the registered Study A search with 3 extra jittered restarts
per joint fit (lcn1.relax.MULTISTART), first 20 roots 990201-990220 -> paired test of the optimisation-failure explanation
of A's false alarms (delta 0) and low exact rates."""
import exp_a as A
from lcn1 import relax as RX

A.SCEN = [("s1", 0.0), ("s1", 0.05), ("s1", 0.10), ("s2", 0.10), ("s5", 0.10)]


def run(job):
    RX.MULTISTART[0] = 3
    return A.run(job)


def jobs():
    return [dict(id=f"ax_{r}", root=r, cap_s=900) for r in A.ROOTS[:20]]
