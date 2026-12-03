"""E4: representational limitation vs saturation (laws limited to <= 2 variables)."""
from fkc001.experiments.common import develop

BUDGET = 60.0
WORLDS = ["T3_012120201", "AND", "XOR", "T3_021210102"]


def jobs():
    out = []
    for i, w in enumerate(WORLDS):
        for s in range(3):
            for lv in (2, None):
                out.append(dict(id=f"e4_{w}_lv{lv}_s{s}", world=w, law_vmax=lv,
                                seed=1103501 + 3 * i + s, budget=BUDGET, cost=BUDGET))
    return out


def run(job):
    return develop(job["world"], job["seed"], job["budget"], cfg=dict(law_vmax=job["law_vmax"]),
                   snapshots=(1.0,), eval_fracs=(1.0,))
