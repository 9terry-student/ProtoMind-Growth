"""Only emits inert synthetic process markers inside its scratch directory."""
from pathlib import Path
import os
import subprocess
import sys
import time


def marker(name):
    Path(name).write_text(str(os.getpid()), encoding="utf-8")


def spawn(mode, scenario):
    return subprocess.Popen([sys.executable, "-I", "-S", "-B", __file__, scenario, mode],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def burn_until(seconds):
    start = time.process_time()
    while time.process_time() - start < seconds:
        sum(i * i for i in range(10_000))


def main(scenario, mode="parent"):
    if mode == "grandchild":
        marker("GRANDCHILD")
        if scenario in ("normal", "missing_cpu", "before_receipt"):
            burn_until(0.08)
        elif scenario == "cpu_limit":
            burn_until(200)
        else:
            while True:
                Path("GRANDCHILD_TICK").touch()
                time.sleep(0.04)
        return
    if mode == "child":
        marker("CHILD")
        children = [spawn("grandchild", scenario) for _ in range(4 if scenario == "cpu_limit" else 1)]
        for child in children:
            child.wait()
        return
    marker("PARENT")
    child = spawn("child", scenario)
    if scenario == "orphan":
        while not Path("GRANDCHILD_TICK").exists():
            time.sleep(0.01)
        return
    child.wait()
    marker("PRE_RECEIPT")
    if scenario == "before_receipt":
        while True:
            time.sleep(0.5)
    if child.returncode == 0:
        with Path("COMPLETE.json").open("x", encoding="utf-8") as out:
            out.write('{"completed":true}')
            out.flush()
            os.fsync(out.fileno())


if __name__ == "__main__":
    main(*sys.argv[1:])
