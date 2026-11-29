"""Archive original bytes, summaries and reproducibility checks for both repositories."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZIP_STORED

HERE = Path(__file__).resolve().parent
BUDGET = 15 * 1024**2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def groups(rows):
    output, chunk, n = [], [], 0
    for file in rows:
        size = file.stat().st_size
        if chunk and n + size > BUDGET:
            output.append(chunk)
            n, chunk = 0, []
        chunk.append(file)
        n += size
    if chunk:
        output.append(chunk)
    return output


def bundle(delivery, out, files):
    with ZipFile(out, "x", compression=ZIP_DEFLATED, compresslevel=5) as arch:
        for f in files:
            mode = ZIP_STORED if f.name.endswith(".gz") else ZIP_DEFLATED
            arch.write(f, f.relative_to(delivery).as_posix(), compress_type=mode)
    with ZipFile(out) as arch:
        assert arch.testzip() is None
        for f in files:
            member = arch.read(f.relative_to(delivery).as_posix())
            assert hashlib.sha256(member).hexdigest() == sha(f)


def cost_life(raw, out):
    data = {}
    for root in sorted(raw.glob("root-*.json")):
        r = json.loads(root.read_bytes())
        for name, world in r.items():
            for arm, a in world["arms"].items():
                for life in a["trajectory"]:
                    key = (name,arm,life["life"]+1)
                    data.setdefault(key,[]).append([life["obs_cumulative"],life["cpu_cumulative"],life["risk"],
                                                    life["memory_bytes"],int(life["stop"]),int(life["goal_met"])])
    with out.open("x",newline="",encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["world","arm","lives","mean_cumulative_obs","mean_cumulative_cpu_ns","mean_independent_risk",
                         "mean_memory_bytes","actual_stop_fraction","independent_goal_fraction"])
        for key, rows in sorted(data.items()):
            writer.writerow([*key,*(sum(values)/len(values) for values in zip(*rows))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("delivery",type=Path)
    a = p.parse_args()
    delivery = a.delivery.resolve()
    board = json.loads((delivery/"VERIFICATION.json").read_bytes())
    assert board["independent_dev_roots"] == 146 and board["exact_reexecution"] == 2
    evidence = HERE/"evidence"
    evidence.mkdir()
    for name in board["runs"]:
        folder = delivery/"runs"/name
        roots = sorted(folder.glob("root-*"))
        assert len(roots) == board["runs"][name]
        metadata = [f for f in folder.iterdir() if f.is_file() and f not in roots]
        for root in roots:
            assert sha(root)==board["raw_files_sha256"][root.relative_to(delivery).as_posix()]
        for i, part in enumerate(groups(roots),1):
            bundle(delivery,evidence/f"AFI_{name}_{i:02d}.zip",sorted(part+metadata))
    for f in delivery.iterdir():
        if f.is_file() and f.suffix in (".json",".csv",".png"):
            shutil.copy2(f,evidence/f.name)
    for name in ("afiLife001","afiMechanism001"):
        shutil.copy2(delivery/"runs"/name/"COMPLETE.json",evidence/f"{name}-summary.json")
    cost_life(delivery/"runs"/"afiLife001",evidence/"afiLife001-cost-curves.csv")
    plot = evidence/"AFI_COST_CURVES.png"
    assert plot.exists()
    metadata = {}
    for f in sorted(HERE.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            metadata[f.relative_to(HERE).as_posix()] = {"bytes":f.stat().st_size, "sha256":sha(f)}
    m = {"study":"H-OMEGA-AFI-001","files":metadata,"unique_dev_roots":board["independent_dev_roots"],
         "protected_roots_executed":0,"raw_files":board["raw_files_sha256"]}
    with (evidence/"SHA256_MANIFEST.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(m,f,indent=2,ensure_ascii=False)
    print("verified",len(metadata),"deliverables and",len(m["raw_files"]),"root records")


if __name__=="__main__":
    main()
