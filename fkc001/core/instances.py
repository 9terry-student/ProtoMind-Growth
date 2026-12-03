"""Initial foundations (instances of the finite-algebra domain).

PROVENANCE: HUMAN_SPECIFIED_PRIOR.  Each instance supplies only a carrier size and
executable tables.  Names are for humans and are never read by the agent.
"""
import numpy as np

# Binary tables T[x][y] on {0,1}.
TWO = {
    "NAND": [[1, 1], [1, 0]],
    "NOR": [[1, 0], [0, 0]],
    "IMP": [[1, 1], [0, 1]],
    "AND": [[0, 0], [0, 1]],
    "XOR": [[0, 1], [1, 0]],
}


def random_table3(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 3, size=(3, 3)).tolist()


def make_prims(name):
    """Returns (k, prims) with prims = [(name, arity, table)]."""
    if name in TWO:
        return 2, [("f", 2, TWO[name])]
    if name == "IMPF":          # implication plus falsum: the reference paper's logic
        return 2, [("f", 2, TWO["IMP"]), ("bot", 0, [0])]
    if name.startswith("R3_"):  # random binary operation on {0,1,2}
        seed = int(name[3:])
        return 3, [("f", 2, random_table3(seed))]
    if name.startswith("T3_"):  # explicit 3-element table, digits row-major, e.g. T3_000001022
        d = [int(c) for c in name[3:]]
        return 3, [("f", 2, np.array(d).reshape(3, 3).tolist())]
    raise ValueError(name)
