"""EVALUATOR-ONLY: Delta* at realised alternates and at quadrature nodes for all observed roots.
Reads eval_data (torch .pt) read-only; replays archived targets Y[...,0] as an integrity check."""
import argparse, io, sys, time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from .common import ROOTS, FAMILIES, probe_node_grid, K_NODES
from .integrity import identity, read_json, require, sha_json, write_worker
from .targets import probe_targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True); ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--K", type=int, default=K_NODES)
    ap.add_argument("--roots", type=str, default="")
    ap.add_argument("--context", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.source))
    import torch
    from pm_astra_next import worlds
    roots = [int(x) for x in a.roots.split(",")] if a.roots else list(ROOTS)
    require(len(roots) == len(set(roots)) and all(r in ROOTS for r in roots), "unexpected roots")
    context = read_json(a.context)
    require(torch.__version__ == context["environment"]["torch"], "torch runtime mismatch")
    context_sha = sha_json(context)
    a.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(a.raw) as z:
        for f in FAMILIES:
            for r in roots:
                t0 = time.time()
                d = torch.load(io.BytesIO(z.read(f"eval_data/{f}_{r}.pt")), weights_only=True, map_location="cpu")
                Q, A, Y = d["Q"].numpy(), d["A"].numpy(), d["Y"].numpy()
                altn, _ = probe_node_grid(A.shape[-1], a.K)
                dr, dn = probe_targets(f, r, Q, A, altn, worlds)
                err = float(np.abs(dr - Y[..., 0]).max())
                ident = identity("tgt", f, r, a.K, context_sha)
                arrays = dict(delta_real=dr, delta_nodes=dn, archived_target=Y[..., 0])
                write_worker(a.out, ident, arrays, dict(replay_max_abs=err, seconds=time.time() - t0))
                print("tgt", f, r, a.K, err, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
