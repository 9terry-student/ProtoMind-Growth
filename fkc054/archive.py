"""Atomically package sealed raw blocks and independently check ZIP/member identities."""
import argparse
from pathlib import Path
from time import process_time, perf_counter
from zipfile import ZipFile, ZipInfo, ZIP_STORED

from fkc046.run import blob
from fkc047.run import load
from .run import ARMS, checksum, plan_for


def package(source, out, cohort, seeds):
    plan = plan_for(cohort)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(plan["seeds"]):
        raise ValueError("archive seeds outside registration")
    if out.exists():
        raise FileExistsError(out)
    staging = out.with_name(out.name+".prepared")
    names = {}
    start, wall = process_time(), perf_counter()
    with ZipFile(staging, "x", compression=ZIP_STORED) as z:
        for s in sorted(seeds):
            files = [("prefix", plan["boundary"])] + [(a, e) for a in ARMS for e in plan["blocks"]]
            for a, e in files:
                chk = source/str(s)/f"{a}-P{e:02d}.checkpoint.json.gz"
                trace = source/str(s)/f"{a}-P{e:02d}.trace.json.gz"
                cp = load(chk)
                h = checksum(trace)
                if (cp["trace_sha256"] != h or cp["identity"]["seed"] != s or cp["arm"] != a
                        or cp["end_period"] != e or cp["identity"]["cohort"] != cohort):
                    raise ValueError("archive checkpoint mismatch")
                for f in (chk, trace):
                    name = f.relative_to(source).as_posix()
                    names[name] = checksum(f)
                    i = ZipInfo(name, date_time=(2026,12,12,0,0,0))
                    z.writestr(i, f.read_bytes())
    with ZipFile(staging) as z:
        from hashlib import sha256
        if z.testzip() is not None or set(z.namelist()) != set(names) or any(
                sha256(z.read(n)).hexdigest() != h for n, h in names.items()):
            raise ValueError("ZIP read-back verification failed")
    staging.replace(out)
    return {"cohort": cohort, "seeds": list(seeds), "entries": names, "zip": out.name,
            "zip_sha256": checksum(out), "zip_bytes": out.stat().st_size,
            "cpu_s": process_time()-start, "wall_s": perf_counter()-wall}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort"); p.add_argument("source", type=Path); p.add_argument("output", type=Path)
    p.add_argument("receipt", type=Path); p.add_argument("seeds", nargs="*", type=int)
    a = p.parse_args()
    receipt = package(a.source, a.output, a.cohort, a.seeds or plan_for(a.cohort)["seeds"])
    with a.receipt.open("xb") as s:
        s.write(blob(receipt)+b"\n")
    print(receipt["zip"], receipt["zip_sha256"], receipt["zip_bytes"], flush=True)


if __name__ == "__main__":
    main()
