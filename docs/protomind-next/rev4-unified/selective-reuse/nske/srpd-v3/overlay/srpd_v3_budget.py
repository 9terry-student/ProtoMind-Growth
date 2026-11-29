"""Linux supervisor for the shared OFFICIAL budget and recoverable shard sessions."""
import ctypes
import json
import math
import os
import signal
import time
from pathlib import Path

import srpd_runtime as RT
from srpd_v3_execution import atomic_json
from srpd_v3_gate import require

CPU_CAP = 24 * 3600
WALL_CAP = 6 * 3600
RSS_CAP = 4 * 2**30
STORAGE_CAP = 32 * 2**30
PACK_WALL = 20 * 60
PACK_CPU = 30 * 60


def plan(requested=None):
    affinity = sorted(os.sched_getaffinity(0))
    cpu = float(len(affinity))
    mem = None
    cgroup = Path("/sys/fs/cgroup")

    def limit(path):
        v = path.read_text().split()[0] if path.is_file() else "max"
        return None if v == "max" else int(v)

    memberships = {}
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, ctr, path = line.split(":", 2)
        memberships.update({name: path for name in ctr.split(",")})
    for controller in ("", "cpu", "memory"):
        mount = cgroup if not controller else cgroup / controller
        node = mount / memberships.get(controller, "/").lstrip("/")
        for folder in (node, *node.parents):
            if not folder.is_relative_to(mount):
                break
            cpu_max = folder / "cpu.max"
            if not controller and cpu_max.is_file():
                quota, period = cpu_max.read_text().split()
                if quota != "max":
                    cpu = min(cpu, int(quota) / int(period))
            if controller == "cpu":
                quota = limit(folder / "cpu.cfs_quota_us")
                period = limit(folder / "cpu.cfs_period_us")
                if quota and quota > 0 and period:
                    cpu = min(cpu, quota / period)
            if controller in ("", "memory"):
                memory = limit(folder / ("memory.max" if not controller else "memory.limit_in_bytes"))
                if memory is not None and memory < (1 << 60):
                    mem = memory if mem is None else min(mem, memory)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            host = int(line.split()[1]) * 1024
            mem = host if mem is None else min(mem, host)
    capacity = min(8, math.floor(cpu), int(mem // (2 * 2**30)) if mem is not None else 0)
    workers = min(4, capacity) if requested is None else requested
    require(type(workers) is int and 1 <= workers <= capacity, "RESOURCE_PLAN_HOLD: workers exceed CPU or memory capacity")
    require((18.7168 / workers) * 3600 < WALL_CAP - PACK_WALL, "RESOURCE_PLAN_HOLD: projected wall budget is insufficient")
    return dict(workers=workers, affinity=affinity, cpu_capacity=cpu, memory_bytes=mem,
                projection_cpu_hours=18.7168, projection_wall_hours=18.7168 / workers)


def proc_snapshot(groups):
    """CPU totals include children already waited by the live process."""
    totals = {gid: 0.0 for gid in groups}
    tree_rss = {gid: 0 for gid in groups}
    for file in Path("/proc").glob("[0-9]*/stat"):
        try:
            raw = file.read_text()
            fields = raw[raw.rfind(")") + 2:].split()
            gid = int(fields[2])
            if gid in totals:
                totals[gid] += sum(map(int, fields[11:15])) / RT.CLK
                tree_rss[gid] += int(fields[21]) * RT.PAGE
        except (OSError, ValueError, IndexError):
            continue
    return totals, tree_rss


def enable_subreaper():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER failed")


class Session:
    def __init__(self, work, binding, resource_plan):
        self.work = work
        self.path = work / "BUDGET_USAGE.json"
        self.started = time.monotonic()
        self.self_cpu = time.process_time()
        self.cpu = self.wall = 0.0
        self.rss = self.storage = 0
        self.groups = {}
        self.history = []
        self.workers = resource_plan["workers"]
        self.binding = binding
        require(not (work / "ENV_ROOTS.json").exists() or self.path.is_file(),
                "root manifest exists without the cumulative budget ledger")
        if self.path.exists():
            old = json.loads(self.path.read_bytes())
            require(old["binding"] == binding and old["workers"] == self.workers, "resume budget binding or shard plan mismatch")
            self.cpu, self.wall = old["cpu_seconds"], old["wall_seconds"]
            self.rss = old["rss_peak_bytes"]
            self.history = old["sessions"]
            if old["active"]:
                stale = old["active_groups"]
                require(all(not any(proc_snapshot([p])[1].values()) for p in stale), "prior session worker group is still active")
                gap = time.time() - old["updated_epoch"]
                require(gap >= 0, "resume clock predates the cumulative budget checkpoint")
                self.cpu += (self.workers + 1) * gap
                self.wall += gap
                self.history.append(dict(kind="INTERRUPTED_ACCOUNTING_RESERVE", elapsed_seconds=gap))
        self.history.append(dict(kind="SESSION_STARTED", epoch=time.time(), resource_plan=resource_plan))
        enable_subreaper()

    def usage(self):
        elapsed = time.monotonic() - self.started
        cpu = time.process_time() - self.self_cpu
        return dict(cpu_seconds=self.cpu + cpu + sum(p["cpu"] for p in self.groups.values()),
                    wall_seconds=self.wall + elapsed, rss_peak_bytes=self.rss, storage_bytes=self.storage)

    def save(self, *, active=True, reserve_pack=False):
        usage = self.usage()
        if reserve_pack:
            usage["cpu_seconds"] += PACK_CPU
            usage["wall_seconds"] += PACK_WALL
        record = dict(usage, updated_epoch=time.time(), binding=self.binding, workers=self.workers,
                      active=active, active_groups=[p for p, state in self.groups.items() if state["rc"] is None],
                      sessions=self.history, process_groups=list(self.groups.values()),
                      finalization_reserve_charged=reserve_pack,
                      limits=dict(cpu_seconds=CPU_CAP, wall_seconds=WALL_CAP, rss_bytes_per_worker=RSS_CAP,
                                  storage_bytes=STORAGE_CAP))
        atomic_json(self.path, record)
        return record

    def start(self, label, fn):
        pid = os.fork()
        if pid == 0:
            try:
                os.setpgid(0, 0)
                signal.signal(signal.SIGINT, signal.SIG_DFL)
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                rc = fn()
            except BaseException:
                import traceback
                with (self.work / f"{label}_failure.log").open("w") as f:
                    traceback.print_exc(file=f)
                rc = 1
            os._exit(int(rc))
        try:
            os.setpgid(pid, pid)
        except ProcessLookupError:
            pass
        self.groups[pid] = dict(label=label, pid=pid, rc=None, cpu=0.0, peak_rss=0, exact_wait4_cpu=0.0)
        self.save()

    def sample(self, auxiliary=None):
        alive = [p for p, state in self.groups.items() if state["rc"] is None]
        cpu, rss = proc_snapshot(alive)
        for p in alive:
            group = self.groups[p]
            group["cpu"] = max(group["cpu"], cpu[p])
            group["peak_rss"] = max(group["peak_rss"], rss[p])
            self.rss = max(self.rss, rss[p])
            # Wait for the group leader and any descendants adopted after a kill.
            while True:
                try:
                    child, status, usage = os.wait4(-p, os.WNOHANG)
                except ChildProcessError:
                    if "leader_status" in group:
                        group["rc"] = group["leader_status"]
                    break
                if not child:
                    break
                group["exact_wait4_cpu"] += usage.ru_utime + usage.ru_stime
                group["cpu"] = max(group["cpu"], group["exact_wait4_cpu"])
                group["peak_rss"] = max(group["peak_rss"], usage.ru_maxrss * 1024)
                self.rss = max(self.rss, group["peak_rss"])
                if child == p:
                    group["leader_status"] = os.waitstatus_to_exitcode(status)
            if "leader_status" in group and group["rc"] is None:
                try:
                    os.killpg(p, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.storage = RT.tree_size(self.work) + (RT.tree_size(auxiliary) if auxiliary else 0)
        return self.usage()

    def stop_groups(self):
        for p, state in self.groups.items():
            if state["rc"] is None:
                try:
                    os.killpg(p, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        until = time.monotonic() + 15
        while self.running() and time.monotonic() < until:
            self.sample()
            time.sleep(0.05)
        require(not self.running(), "unable to reap every worker group")

    def running(self):
        return any(p["rc"] is None for p in self.groups.values())

    def wait(self, auxiliary=None, poll=1.0, progress=print):
        last = 0.0
        while True:
            usage = self.sample(auxiliary)
            reason = None
            if usage["cpu_seconds"] >= CPU_CAP - PACK_CPU:
                reason = "CPU_BUDGET"
            elif usage["wall_seconds"] >= WALL_CAP - PACK_WALL:
                reason = "WALL_BUDGET"
            elif self.rss > RSS_CAP:
                reason = "RSS_BUDGET"
            elif self.storage * 2 + sum(p.stat().st_size for p in self.work.parent.glob("SRPD_OFFICIAL_*.zip")) >= STORAGE_CAP:
                reason = "STORAGE_AND_PACKAGING_BUDGET"
            if reason:
                self.stop_groups()
                self.history.append(dict(kind="BUDGET_HOLD", reason=reason))
                self.save()
                return reason
            self.save()
            if time.monotonic() - last >= 30 or not self.running():
                finished = list((self.work / "envs").glob("*/VERIFIED_ENV.json"))
                active = [p["label"] for p in self.groups.values() if p["rc"] is None]
                recent = max(finished, key=lambda p: p.stat().st_mtime).parent.name if finished else None
                progress(f"Verified environments {len(finished)}/64 | active {active} | CPU {usage['cpu_seconds']/3600:.3f} h"
                         f" | wall {usage['wall_seconds']/3600:.3f} h | recent checkpoint {recent}", flush=True)
                last = time.monotonic()
            if not self.running():
                return None
            time.sleep(poll)
